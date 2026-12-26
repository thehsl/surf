use std::any::Any;
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};
use rayon::prelude::*;

use crate::annotate::{ModelStore, SpliceModel, SpliceTrainer, TrainingContig};
use crate::io::{TextReader, TextWriter};
use crate::mapping::ComplexMapping;
use crate::seq::{PackedSeq, Strand};
use crate::site::{PredictedSpliceSite, SpliceSiteKind, num_site_positions};
use crate::wavelet::{DEFAULT_RECEIVE, FeatureExtractor, WaveletConfig};

const MODEL_MAGIC: &str = "surf-glm-v1";
const CHUNK_SITES: usize = 2048;
const MIN_STD: f64 = 1e-12;
const DEFAULT_MAX_ITERS: usize = 50;
const GRAD_TOL: f64 = 1e-7;
const ARMIJO_C1: f64 = 1e-4;
const MIN_ALPHA: f64 = 1e-12;
const DEGENERATE_LOGIT: f64 = 30.0;
const F1_BINS: usize = 4096;
const F1_REFINE_LIMIT: usize = 262_144;
const EPS: f64 = 1e-12;

#[inline]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn binary_cross_entropy(logit: f64, label: bool) -> f64 {
    logit.max(0.0) - logit * f64::from(u8::from(label)) + (-logit.abs()).exp().ln_1p()
}

pub fn cholesky_solve(
    a: ArrayView2<'_, f64>,
    b: ArrayView1<'_, f64>,
) -> Result<Array1<f64>, String> {
    let n = a.nrows();
    if n == 0 || a.ncols() != n || b.len() != n {
        return Err("invalid linear system dimensions".into());
    }
    let mut l = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[(i, j)];
            for k in 0..j {
                sum -= l[(i, k)] * l[(j, k)];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err("matrix is not positive definite".into());
                }
                l[(i, j)] = sum.sqrt();
            } else {
                l[(i, j)] = sum / l[(j, j)];
            }
        }
    }
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        y[i] = (b[i] - (0..i).map(|k| l[(i, k)] * y[k]).sum::<f64>()) / l[(i, i)];
    }
    let mut x = Array1::<f64>::zeros(n);
    for i in (0..n).rev() {
        let val = (y[i] - ((i + 1)..n).map(|k| l[(k, i)] * x[k]).sum::<f64>()) / l[(i, i)];
        if !val.is_finite() {
            return Err("non-finite solution in Cholesky solve".into());
        }
        x[i] = val;
    }
    Ok(x)
}

fn sweep_f1_group(
    items: &mut [(f64, bool)],
    total_pos: usize,
    tp: &mut usize,
    fp: &mut usize,
    best_f1: &mut f64,
    best_val: &mut f64,
) {
    items.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut i = 0;
    while i < items.len() {
        let v = items[i].0;
        while i < items.len() && items[i].0.to_bits() == v.to_bits() {
            if items[i].1 {
                *tp += 1;
            } else {
                *fp += 1;
            }
            i += 1;
        }
        let f1 = (2 * *tp) as f64 / (total_pos + *tp + *fp) as f64;
        if f1 > *best_f1 {
            (*best_f1, *best_val) = (f1, v);
        }
    }
}

fn should_refine_hist(plan: &(Vec<bool>, usize, f64, f64), lo: f64, hi: f64) -> bool {
    plan.1 > F1_REFINE_LIMIT && (plan.3 - plan.2) < (hi - lo) * 0.5
}

fn merge_opt_pair<T>(
    mut a: [Option<T>; 2],
    mut b: [Option<T>; 2],
    merge: impl Fn(T, T) -> T,
) -> [Option<T>; 2] {
    for h in 0..2 {
        a[h] = match (a[h].take(), b[h].take()) {
            (Some(x), Some(y)) => Some(merge(x, y)),
            (x, y) => x.or(y),
        };
    }
    a
}

fn par_stream_chunks<Acc: Send>(
    contigs: &[TrainingContig<'_>],
    extractor: &dyn FeatureExtractor,
    tasks: &[ContigTask],
    init: impl Fn() -> Acc + Sync + Send,
    step: impl Fn(&mut Acc, &ContigTask, &[f64]) + Sync,
    merge: impl Fn(Acc, Acc) -> Acc + Sync + Send,
) -> Acc {
    let dim = extractor.dim();
    let init_ref = &init;
    tasks
        .par_iter()
        .fold(
            || (vec![0.0f64; CHUNK_SITES * dim], init_ref()),
            |(mut raw, mut acc), task| {
                let needed = task.len * dim;
                extractor.extract_chunk(
                    contigs[task.contig_idx].seq,
                    task.start,
                    task.len,
                    contigs[task.contig_idx].strand,
                    &mut raw[..needed],
                );
                step(&mut acc, task, &raw[..needed]);
                (raw, acc)
            },
        )
        .map(|(_, acc)| acc)
        .reduce(init_ref, merge)
}

pub fn f1_optimal_threshold(probs: &[f64], labels: &[bool]) -> f64 {
    assert_eq!(probs.len(), labels.len());
    let total_pos = labels.iter().filter(|&&y| y).count();
    if total_pos == 0 {
        return 0.5;
    }
    let min_pos = probs
        .iter()
        .zip(labels)
        .filter_map(|(&p, &y)| y.then_some(p))
        .fold(f64::INFINITY, f64::min);
    let mut pairs: Vec<(f64, bool)> = probs
        .iter()
        .copied()
        .zip(labels.iter().copied())
        .filter(|&(p, _)| p >= min_pos)
        .collect();
    if pairs.is_empty() {
        return 0.5;
    }
    let (mut tp, mut fp, mut best_f1, mut best_t) = (0usize, 0usize, -1.0f64, pairs[0].0);
    sweep_f1_group(
        &mut pairs,
        total_pos,
        &mut tp,
        &mut fp,
        &mut best_f1,
        &mut best_t,
    );
    best_t
}

#[derive(Clone)]
struct F1Histogram {
    total_pos: usize,
    lo: f64,
    hi: f64,
    inv_width: f64,
    pos: Vec<usize>,
    neg: Vec<usize>,
    tp_above: usize,
    fp_above: usize,
}

impl F1Histogram {
    fn new(total_pos: usize, lo: f64, hi: f64) -> Self {
        let width = hi - lo;
        Self {
            total_pos,
            lo,
            hi,
            inv_width: if width > 0.0 {
                F1_BINS as f64 / width
            } else {
                0.0
            },
            pos: vec![0; F1_BINS],
            neg: vec![0; F1_BINS],
            tp_above: 0,
            fp_above: 0,
        }
    }

    #[inline]
    fn bin_of(&self, val: f64) -> Option<usize> {
        if val < self.lo || val > self.hi {
            None
        } else if val >= self.hi {
            Some(F1_BINS - 1)
        } else {
            Some((((val - self.lo) * self.inv_width) as usize).min(F1_BINS - 1))
        }
    }

    #[inline]
    fn push(&mut self, val: f64, is_pos: bool) {
        if val > self.hi {
            if is_pos {
                self.tp_above += 1;
            } else {
                self.fp_above += 1;
            }
        } else if let Some(b) = self.bin_of(val) {
            if is_pos {
                self.pos[b] += 1;
            } else {
                self.neg[b] += 1;
            }
        }
    }

    fn merge(mut self, other: Self) -> Self {
        for b in 0..F1_BINS {
            self.pos[b] += other.pos[b];
            self.neg[b] += other.neg[b];
        }
        self.tp_above += other.tp_above;
        self.fp_above += other.fp_above;
        self
    }

    fn active_plan(&self) -> (Vec<bool>, usize, f64, f64) {
        let (mut best_lower, mut tp_hi, mut fp_hi) = (-1.0f64, self.tp_above, self.fp_above);
        for b in (0..F1_BINS).rev() {
            tp_hi += self.pos[b];
            fp_hi += self.neg[b];
            if tp_hi > 0 {
                best_lower =
                    best_lower.max((2 * tp_hi) as f64 / (self.total_pos + tp_hi + fp_hi) as f64);
            }
        }
        let mut active = vec![false; F1_BINS];
        let (mut sites, mut first, mut last) = (0usize, None, 0usize);
        (tp_hi, fp_hi) = (self.tp_above, self.fp_above);
        for b in (0..F1_BINS).rev() {
            let tp_all = tp_hi + self.pos[b];
            let upper = if tp_all == 0 {
                0.0
            } else {
                (2 * tp_all) as f64 / (self.total_pos + tp_all + fp_hi) as f64
            };
            if self.pos[b] > 0 && upper + EPS >= best_lower {
                active[b] = true;
                sites += self.pos[b] + self.neg[b];
                if first.is_none() {
                    last = b;
                }
                first = Some(b);
            }
            tp_hi = tp_all;
            fp_hi += self.neg[b];
        }
        let w = (self.hi - self.lo) / F1_BINS as f64;
        let (new_lo, new_hi) = first.map_or((self.lo, self.hi), |fa| {
            (
                self.lo + fa as f64 * w,
                if last + 1 == F1_BINS {
                    self.hi
                } else {
                    self.lo + (last + 1) as f64 * w
                },
            )
        });
        (active, sites, new_lo, new_hi)
    }

    fn resolve_exact(&self, active: &[bool], mut buckets: Vec<Vec<(f64, bool)>>) -> f64 {
        let (mut tp, mut fp, mut best_f1, mut best_val) =
            (self.tp_above, self.fp_above, -1.0f64, self.hi);
        for b in (0..F1_BINS).rev() {
            if !active[b] {
                tp += self.pos[b];
                fp += self.neg[b];
                continue;
            }
            sweep_f1_group(
                &mut buckets[b],
                self.total_pos,
                &mut tp,
                &mut fp,
                &mut best_f1,
                &mut best_val,
            );
        }
        best_val
    }
}

pub fn streaming_f1_optimal_threshold<F>(
    total_pos: usize,
    mut lo: f64,
    mut hi: f64,
    visit_all: F,
) -> f64
where
    F: Fn(&mut dyn FnMut(f64, bool)),
{
    if total_pos == 0 || !lo.is_finite() || !hi.is_finite() {
        return 0.5;
    }
    while hi > lo {
        let mut hist = F1Histogram::new(total_pos, lo, hi);
        visit_all(&mut |val, y| hist.push(val, y));
        let plan = hist.active_plan();
        if should_refine_hist(&plan, lo, hi) {
            (lo, hi) = (plan.2, plan.3);
            continue;
        }
        let mut buckets: Vec<Vec<(f64, bool)>> = (0..F1_BINS).map(|_| Vec::new()).collect();
        visit_all(&mut |val, y| {
            if let Some(b) = hist.bin_of(val)
                && plan.0[b]
            {
                buckets[b].push((val, y));
            }
        });
        return hist.resolve_exact(&plan.0, buckets);
    }
    lo
}

#[derive(Clone, Debug, PartialEq)]
struct MomentAccumulator {
    count: usize,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl MomentAccumulator {
    fn new(dim: usize) -> Self {
        Self {
            count: 0,
            mean: vec![0.0; dim],
            m2: vec![0.0; dim],
        }
    }

    fn push_row(&mut self, row: &[f64]) {
        self.count += 1;
        let inv_n = 1.0 / self.count as f64;
        for (j, &x) in row.iter().enumerate() {
            let d1 = x - self.mean[j];
            self.mean[j] += d1 * inv_n;
            self.m2[j] += d1 * (x - self.mean[j]);
        }
    }

    fn merge(mut self, other: Self) -> Self {
        if other.count == 0 {
            return self;
        }
        if self.count == 0 {
            return other;
        }
        let (na, nb) = (self.count as f64, other.count as f64);
        let nab = na + nb;
        for j in 0..self.mean.len() {
            let d = other.mean[j] - self.mean[j];
            self.mean[j] += d * (nb / nab);
            self.m2[j] += other.m2[j] + d * d * (na * nb / nab);
        }
        self.count += other.count;
        self
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FeatureStandardizer {
    input_dim: usize,
    active_cols: Vec<usize>,
    means: Vec<f64>,
    inv_stds: Vec<f64>,
}

impl FeatureStandardizer {
    pub fn new(
        input_dim: usize,
        active_cols: Vec<usize>,
        means: Vec<f64>,
        inv_stds: Vec<f64>,
    ) -> Result<Self, String> {
        if active_cols.len() != means.len() || active_cols.len() != inv_stds.len() {
            return Err("standardizer active column length mismatch".into());
        }
        for (i, &col) in active_cols.iter().enumerate() {
            if col >= input_dim {
                return Err(format!("active column {col} >= input_dim {input_dim}"));
            }
            if i > 0 && active_cols[i - 1] >= col {
                return Err("active columns must be strictly increasing".into());
            }
            if !means[i].is_finite() || !inv_stds[i].is_finite() || inv_stds[i] <= 0.0 {
                return Err("invalid standardizer statistics".into());
            }
        }
        Ok(Self {
            input_dim,
            active_cols,
            means,
            inv_stds,
        })
    }

    pub fn from_matrix(raw: ArrayView2<'_, f64>) -> Self {
        let mut acc = MomentAccumulator::new(raw.ncols());
        for row in raw.rows() {
            if let Some(s) = row.to_slice() {
                acc.push_row(s);
            } else {
                acc.push_row(&row.iter().copied().collect::<Vec<_>>());
            }
        }
        Self::from_accumulator(acc)
    }

    fn from_accumulator(acc: MomentAccumulator) -> Self {
        let input_dim = acc.mean.len();
        let (mut active_cols, mut means, mut inv_stds) = (Vec::new(), Vec::new(), Vec::new());
        if acc.count > 0 {
            let n = acc.count as f64;
            for j in 0..input_dim {
                let std = (acc.m2[j] / n).max(0.0).sqrt();
                if std > MIN_STD {
                    active_cols.push(j);
                    means.push(acc.mean[j]);
                    inv_stds.push(1.0 / std);
                }
            }
        }
        Self {
            input_dim,
            active_cols,
            means,
            inv_stds,
        }
    }

    #[inline]
    pub fn input_dim(&self) -> usize {
        self.input_dim
    }
    #[inline]
    pub fn active_dim(&self) -> usize {
        self.active_cols.len()
    }
    #[inline]
    pub fn active_cols(&self) -> &[usize] {
        &self.active_cols
    }
    #[inline]
    pub fn means(&self) -> &[f64] {
        &self.means
    }
    #[inline]
    pub fn inv_stds(&self) -> &[f64] {
        &self.inv_stds
    }

    pub fn transform_into(&self, raw: &[f64], rows: usize, dst: &mut Array2<f64>) {
        assert_eq!(raw.len(), rows * self.input_dim);
        let k = self.active_cols.len();
        if dst.dim() != (rows, k) {
            *dst = Array2::zeros((rows, k));
        }
        let out = dst.as_slice_mut().expect("contiguous standardizer buffer");
        for r in 0..rows {
            let src = &raw[r * self.input_dim..(r + 1) * self.input_dim];
            let row = &mut out[r * k..(r + 1) * k];
            for (i, &col) in self.active_cols.iter().enumerate() {
                row[i] = (src[col] - self.means[i]) * self.inv_stds[i];
            }
        }
    }

    pub fn transform_batch(&self, raw: ArrayView2<'_, f64>) -> Array2<f64> {
        let mut out = Array2::zeros((raw.nrows(), self.active_cols.len()));
        if let Some(slice) = raw.as_slice() {
            self.transform_into(slice, raw.nrows(), &mut out);
        } else {
            self.transform_into(
                &raw.iter().copied().collect::<Vec<_>>(),
                raw.nrows(),
                &mut out,
            );
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct EvalStats {
    pub loss: f64,
    pub grad: Array1<f64>,
    pub hess: Array2<f64>,
}

impl EvalStats {
    fn zeros(active_dim: usize) -> Self {
        let p = 1 + active_dim;
        Self {
            loss: 0.0,
            grad: Array1::zeros(p),
            hess: Array2::zeros((p, p)),
        }
    }

    fn merge(mut self, other: Self) -> Self {
        self.loss += other.loss;
        self.grad += &other.grad;
        self.hess += &other.hess;
        self
    }

    fn finalize(mut self, params: &[f64], total_sites: usize) -> (f64, Array1<f64>, Array2<f64>) {
        let inv_n = 1.0 / total_sites as f64;
        let reg_sq: f64 = params[1..].iter().map(|w| w * w).sum();
        self.grad[0] *= inv_n;
        self.hess[(0, 0)] *= inv_n;
        for j in 1..params.len() {
            self.grad[j] = (self.grad[j] + params[j]) * inv_n;
            self.hess[(0, j)] *= inv_n;
            self.hess[(j, 0)] *= inv_n;
            for c in 1..params.len() {
                self.hess[(j, c)] *= inv_n;
            }
            self.hess[(j, j)] += inv_n;
        }
        ((self.loss + 0.5 * reg_sq) * inv_n, self.grad, self.hess)
    }
}

#[derive(Default)]
struct EvalScratch {
    eta: Vec<f64>,
    r: Vec<f64>,
    wt: Vec<f64>,
    wz: Array2<f64>,
}

fn accumulate_chunk_stats(
    params: &[f64],
    z: ArrayView2<'_, f64>,
    labels: &[bool],
    acc: &mut EvalStats,
    sc: &mut EvalScratch,
) {
    let (n, k) = z.dim();
    assert_eq!(n, labels.len());
    assert_eq!(params.len(), 1 + k);
    if n == 0 {
        return;
    }
    sc.eta.clear();
    sc.eta.resize(n, params[0]);
    if k > 0 {
        let mut eta_arr = Array1::from_vec(std::mem::take(&mut sc.eta));
        ndarray::linalg::general_mat_vec_mul(
            1.0,
            &z,
            &ArrayView1::from(&params[1..]),
            1.0,
            &mut eta_arr,
        );
        sc.eta = eta_arr.into_raw_vec_and_offset().0;
    }
    sc.r.clear();
    sc.wt.clear();
    sc.r.reserve(n);
    sc.wt.reserve(n);
    let (mut g0, mut h00) = (0.0f64, 0.0f64);
    for (i, &y_bool) in labels.iter().enumerate() {
        let e = sc.eta[i];
        acc.loss += binary_cross_entropy(e, y_bool);
        let p = sigmoid(e);
        let diff = p - f64::from(u8::from(y_bool));
        let wt = p * (1.0 - p);
        sc.r.push(diff);
        sc.wt.push(wt);
        g0 += diff;
        h00 += wt;
    }
    acc.grad[0] += g0;
    acc.hess[(0, 0)] += h00;
    if k > 0 {
        let gw = z.t().dot(&ArrayView1::from(sc.r.as_slice()));
        let h0w = z.t().dot(&ArrayView1::from(sc.wt.as_slice()));
        for c in 0..k {
            acc.grad[1 + c] += gw[c];
            acc.hess[(0, 1 + c)] += h0w[c];
            acc.hess[(1 + c, 0)] += h0w[c];
        }
        if sc.wz.dim() != (n, k) {
            sc.wz = Array2::zeros((n, k));
        }
        let z_s = z.as_slice().expect("contiguous standardized buffer");
        let wz_s = sc.wz.as_slice_mut().expect("contiguous weighted buffer");
        for i in 0..n {
            let wt = sc.wt[i];
            for c in 0..k {
                wz_s[i * k + c] = wt * z_s[i * k + c];
            }
        }
        ndarray::linalg::general_mat_mul(
            1.0,
            &z.t(),
            &sc.wz,
            1.0,
            &mut acc.hess.slice_mut(s![1.., 1..]),
        );
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GlmHead {
    bias: f64,
    threshold: f64,
    weights: Array1<f64>,
}

impl GlmHead {
    pub fn from_params(active_dim: usize, params: &[f64], threshold: f64) -> Result<Self, String> {
        if params.len() != 1 + active_dim {
            return Err(format!(
                "expected {} head params (active_dim={active_dim}), got {}",
                1 + active_dim,
                params.len()
            ));
        }
        if !threshold.is_finite() || params.iter().any(|v| !v.is_finite()) {
            return Err("non-finite head parameter or threshold".into());
        }
        Ok(Self {
            bias: params[0],
            threshold,
            weights: Array1::from_vec(params[1..].to_vec()),
        })
    }

    pub fn to_params(&self) -> Vec<f64> {
        std::iter::once(self.bias)
            .chain(self.weights.iter().copied())
            .collect()
    }

    #[inline]
    pub fn bias(&self) -> f64 {
        self.bias
    }
    #[inline]
    pub fn threshold(&self) -> f64 {
        self.threshold
    }
    #[inline]
    pub fn weights(&self) -> &Array1<f64> {
        &self.weights
    }
    #[inline]
    pub fn active_dim(&self) -> usize {
        self.weights.len()
    }

    pub fn logits_batch(&self, z: ArrayView2<'_, f64>) -> Array1<f64> {
        assert_eq!(z.ncols(), self.weights.len());
        if self.weights.is_empty() {
            return Array1::from_elem(z.nrows(), self.bias);
        }
        z.dot(&self.weights) + self.bias
    }

    pub fn probs_batch(&self, z: ArrayView2<'_, f64>) -> Array1<f64> {
        self.logits_batch(z).mapv(sigmoid)
    }

    pub fn loss_and_grad_batch(
        active_dim: usize,
        params: &[f64],
        z: ArrayView2<'_, f64>,
        labels: &[bool],
    ) -> (f64, Vec<f64>) {
        let mut acc = EvalStats::zeros(active_dim);
        accumulate_chunk_stats(params, z, labels, &mut acc, &mut EvalScratch::default());
        (acc.loss, acc.grad.to_vec())
    }
}

pub trait StandardizedSource: Sync {
    fn total_sites(&self) -> usize;
    fn num_positives(&self) -> usize;
    fn sum_eval_stats(&self, active_dim: usize, params: &[f64]) -> EvalStats;
    fn collect_probs_and_labels(&self, head: &GlmHead) -> (Vec<f64>, Vec<bool>);
}

pub struct MatrixSource<'a> {
    z: ArrayView2<'a, f64>,
    labels: &'a [bool],
    positives: usize,
}

impl<'a> MatrixSource<'a> {
    pub fn new(z: ArrayView2<'a, f64>, labels: &'a [bool]) -> Self {
        assert_eq!(z.nrows(), labels.len());
        Self {
            z,
            labels,
            positives: labels.iter().filter(|&&y| y).count(),
        }
    }
}

impl StandardizedSource for MatrixSource<'_> {
    fn total_sites(&self) -> usize {
        self.labels.len()
    }
    fn num_positives(&self) -> usize {
        self.positives
    }
    fn sum_eval_stats(&self, active_dim: usize, params: &[f64]) -> EvalStats {
        let mut acc = EvalStats::zeros(active_dim);
        accumulate_chunk_stats(
            params,
            self.z,
            self.labels,
            &mut acc,
            &mut EvalScratch::default(),
        );
        acc
    }
    fn collect_probs_and_labels(&self, head: &GlmHead) -> (Vec<f64>, Vec<bool>) {
        (head.probs_batch(self.z).to_vec(), self.labels.to_vec())
    }
}

fn newton_step(grad: &Array1<f64>, hess: &Array2<f64>) -> Option<(Array1<f64>, f64)> {
    let solve_ok = |h: &Array2<f64>| {
        cholesky_solve(h.view(), grad.view()).ok().and_then(|step| {
            let dd = grad.dot(&step);
            (dd.is_finite() && dd > 0.0).then_some((step, dd))
        })
    };
    if let Some(res) = solve_ok(hess) {
        return Some(res);
    }
    let mut damped = hess.clone();
    for j in 0..grad.len() {
        damped[(j, j)] += EPS;
    }
    solve_ok(&damped).or_else(|| {
        let dd = grad.dot(grad);
        (dd.is_finite() && dd > 0.0).then(|| (grad.clone(), dd))
    })
}

fn grad_inf(grad: &Array1<f64>) -> f64 {
    grad.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()))
}

struct HeadState {
    params: Vec<f64>,
    cost: f64,
    grad: Array1<f64>,
    hess: Array2<f64>,
    done: bool,
    degenerate: bool,
}

impl HeadState {
    fn init(active_dim: usize, total_sites: usize, positives: usize) -> Self {
        let p = 1 + active_dim;
        let mut params = vec![0.0; p];
        let degenerate = total_sites == 0 || positives == 0 || positives >= total_sites;
        params[0] = if total_sites == 0 || positives == 0 {
            -DEGENERATE_LOGIT
        } else if positives >= total_sites {
            DEGENERATE_LOGIT
        } else {
            let p0 = positives as f64 / total_sites as f64;
            (p0 / (1.0 - p0)).ln()
        };
        Self {
            params,
            cost: f64::INFINITY,
            grad: Array1::zeros(p),
            hess: Array2::zeros((p, p)),
            done: degenerate,
            degenerate,
        }
    }

    fn update(&mut self, stats: EvalStats, params: Vec<f64>, total_sites: usize) {
        let (c, g, h) = stats.finalize(&params, total_sites);
        (self.params, self.cost, self.grad, self.hess) = (params, c, g, h);
    }
}

fn fit_heads(
    active_dim: usize,
    total_sites: usize,
    positives: &[usize],
    max_iters: usize,
    eval: impl Fn(&[Option<&[f64]>]) -> Vec<Option<EvalStats>>,
) -> Vec<HeadState> {
    let n_heads = positives.len();
    let mut states: Vec<HeadState> = positives
        .iter()
        .map(|&p| HeadState::init(active_dim, total_sites, p))
        .collect();
    let init_eval = {
        let init_params: Vec<Option<&[f64]>> = states
            .iter()
            .map(|s| (!s.degenerate).then_some(s.params.as_slice()))
            .collect();
        eval(&init_params)
    };
    for (s, st) in states.iter_mut().zip(init_eval) {
        if let Some(stats) = st {
            s.update(stats, s.params.clone(), total_sites);
        }
    }
    for _ in 0..max_iters {
        let mut steps = vec![None; n_heads];
        let mut any_active = false;
        for (i, s) in states.iter_mut().enumerate() {
            if s.done {
                continue;
            }
            if grad_inf(&s.grad) < GRAD_TOL {
                s.done = true;
                continue;
            }
            match newton_step(&s.grad, &s.hess) {
                Some(sd) => {
                    steps[i] = Some(sd);
                    any_active = true;
                }
                None => s.done = true,
            }
        }
        if !any_active {
            break;
        }
        let mut testing: Vec<bool> = steps.iter().map(Option::is_some).collect();
        let mut alphas = vec![1.0f64; n_heads];
        while testing.iter().any(|&t| t) {
            let cands: Vec<Option<Vec<f64>>> = (0..n_heads)
                .map(|i| {
                    testing[i].then(|| {
                        let (step, _) = steps[i].as_ref().unwrap();
                        states[i]
                            .params
                            .iter()
                            .zip(step.iter())
                            .map(|(&p, &d)| p - alphas[i] * d)
                            .collect()
                    })
                })
                .collect();
            let refs: Vec<Option<&[f64]>> = cands.iter().map(Option::as_deref).collect();
            for ((i, res), cand) in eval(&refs).into_iter().enumerate().zip(cands) {
                if !testing[i] {
                    continue;
                }
                let (cand, stats) = (cand.unwrap(), res.unwrap());
                let (_, dd) = steps[i].as_ref().unwrap();
                let (c, g, h) = stats.finalize(&cand, total_sites);
                if c.is_finite() && c <= states[i].cost - ARMIJO_C1 * alphas[i] * dd {
                    (
                        states[i].params,
                        states[i].cost,
                        states[i].grad,
                        states[i].hess,
                    ) = (cand, c, g, h);
                    testing[i] = false;
                } else if alphas[i] <= MIN_ALPHA {
                    states[i].done = true;
                    testing[i] = false;
                } else {
                    alphas[i] *= 0.5;
                }
            }
        }
    }
    states
}

pub fn fit_head_from_source(
    active_dim: usize,
    source: &dyn StandardizedSource,
    max_iters: usize,
) -> GlmHead {
    let state = fit_heads(
        active_dim,
        source.total_sites(),
        &[source.num_positives()],
        max_iters,
        |params| vec![params[0].map(|p| source.sum_eval_stats(active_dim, p))],
    )
    .pop()
    .unwrap();
    let thresh = if state.degenerate {
        0.5
    } else {
        let prov = GlmHead::from_params(active_dim, &state.params, 0.5).unwrap();
        let (probs, labels) = source.collect_probs_and_labels(&prov);
        f1_optimal_threshold(&probs, &labels)
    };
    GlmHead::from_params(active_dim, &state.params, thresh).unwrap()
}

pub fn fit_head_matrix(z: ArrayView2<'_, f64>, labels: &[bool], max_iters: usize) -> GlmHead {
    let source = MatrixSource::new(z, labels);
    fit_head_from_source(z.ncols(), &source, max_iters)
}

struct ContigTask {
    contig_idx: usize,
    start: usize,
    len: usize,
}

#[derive(Clone)]
struct FoldedHead {
    bias: f64,
    weights: Vec<f64>,
    logit_thresh: f64,
}

impl FoldedHead {
    fn from_head(std: &FeatureStandardizer, head: &GlmHead) -> Self {
        let mut weights = vec![0.0f64; std.input_dim()];
        let mut bias = head.bias();
        for (i, &col) in std.active_cols().iter().enumerate() {
            let w_raw = head.weights()[i] * std.inv_stds()[i];
            weights[col] = w_raw;
            bias -= w_raw * std.means()[i];
        }
        let t = head.threshold();
        let logit_thresh = if t <= 0.0 {
            f64::NEG_INFINITY
        } else if t >= 1.0 {
            f64::INFINITY
        } else {
            (t / (1.0 - t)).ln()
        };
        Self {
            bias,
            weights,
            logit_thresh,
        }
    }

    #[inline]
    fn dot(&self, row: &[f64]) -> f64 {
        row.iter()
            .zip(&self.weights)
            .fold(self.bias, |acc, (&x, &w)| acc + x * w)
    }
}

fn find_dual_thresholds(
    contigs: &[TrainingContig<'_>],
    extractor: &dyn FeatureExtractor,
    tasks: &[ContigTask],
    masks: [&[Vec<bool>]; 2],
    heads: [&FoldedHead; 2],
    degenerate: [bool; 2],
) -> [f64; 2] {
    let dim = extractor.dim();
    let mut counts = [0usize; 2];
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    let mut raw = vec![0.0f64; CHUNK_SITES * dim];
    for task in tasks {
        let m = [
            &masks[0][task.contig_idx][task.start..task.start + task.len],
            &masks[1][task.contig_idx][task.start..task.start + task.len],
        ];
        if (!degenerate[0] && m[0].iter().any(|&y| y))
            || (!degenerate[1] && m[1].iter().any(|&y| y))
        {
            let needed = task.len * dim;
            extractor.extract_chunk(
                contigs[task.contig_idx].seq,
                task.start,
                task.len,
                contigs[task.contig_idx].strand,
                &mut raw[..needed],
            );
            for r in 0..task.len {
                let row = &raw[r * dim..(r + 1) * dim];
                for h in 0..2 {
                    if !degenerate[h] && m[h][r] {
                        let v = heads[h].dot(row);
                        counts[h] += 1;
                        lo[h] = lo[h].min(v);
                        hi[h] = hi[h].max(v);
                    }
                }
            }
        }
    }
    let mut out = [f64::NAN; 2];
    for h in 0..2 {
        if degenerate[h] || counts[h] == 0 {
            out[h] = 0.5;
        } else if lo[h] >= hi[h] {
            out[h] = sigmoid(lo[h]);
        }
    }
    while out.iter().any(|v| v.is_nan()) {
        let active_h = [out[0].is_nan(), out[1].is_nan()];
        let hists = par_stream_chunks(
            contigs,
            extractor,
            tasks,
            || {
                [
                    active_h[0].then(|| F1Histogram::new(counts[0], lo[0], hi[0])),
                    active_h[1].then(|| F1Histogram::new(counts[1], lo[1], hi[1])),
                ]
            },
            |hs, task, raw| {
                for r in 0..task.len {
                    let row = &raw[r * dim..(r + 1) * dim];
                    for h in 0..2 {
                        if let Some(hist) = hs[h].as_mut() {
                            hist.push(heads[h].dot(row), masks[h][task.contig_idx][task.start + r]);
                        }
                    }
                }
            },
            |a, b| merge_opt_pair(a, b, F1Histogram::merge),
        );
        let plans = [
            hists[0].as_ref().map(F1Histogram::active_plan),
            hists[1].as_ref().map(F1Histogram::active_plan),
        ];
        let refine = [0, 1].map(|h| {
            plans[h]
                .as_ref()
                .is_some_and(|p| should_refine_hist(p, lo[h], hi[h]))
        });
        let collect = [0, 1].map(|h| active_h[h] && !refine[h]);
        if collect[0] || collect[1] {
            let items = par_stream_chunks(
                contigs,
                extractor,
                tasks,
                || [Vec::<(usize, f64, bool)>::new(), Vec::new()],
                |bs, task, raw| {
                    for r in 0..task.len {
                        let row = &raw[r * dim..(r + 1) * dim];
                        for h in 0..2 {
                            if collect[h]
                                && let (Some(hist), Some(plan)) =
                                    (hists[h].as_ref(), plans[h].as_ref())
                            {
                                let v = heads[h].dot(row);
                                if let Some(b) = hist.bin_of(v)
                                    && plan.0[b]
                                {
                                    bs[h].push((b, v, masks[h][task.contig_idx][task.start + r]));
                                }
                            }
                        }
                    }
                },
                |mut a, b| {
                    a[0].extend(b[0].iter().copied());
                    a[1].extend(b[1].iter().copied());
                    a
                },
            );
            for h in 0..2 {
                if collect[h]
                    && let (Some(hist), Some(plan)) = (hists[h].as_ref(), plans[h].as_ref())
                {
                    let mut buckets: Vec<Vec<(f64, bool)>> =
                        (0..F1_BINS).map(|_| Vec::new()).collect();
                    for &(b, v, y) in &items[h] {
                        buckets[b].push((v, y));
                    }
                    out[h] = sigmoid(hist.resolve_exact(&plan.0, buckets));
                }
            }
        }
        for h in 0..2 {
            if refine[h]
                && let Some(p) = plans[h].as_ref()
            {
                (lo[h], hi[h]) = (p.2, p.3);
            }
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub struct GlmModel {
    config: WaveletConfig,
    standardizer: FeatureStandardizer,
    donor: GlmHead,
    acceptor: GlmHead,
    donor_folded: FoldedHead,
    acceptor_folded: FoldedHead,
}

impl GlmModel {
    pub fn new(
        config: WaveletConfig,
        standardizer: FeatureStandardizer,
        donor: GlmHead,
        acceptor: GlmHead,
    ) -> Result<Self, String> {
        config.validate()?;
        let expected_dim = config.dim();
        if standardizer.input_dim() != expected_dim {
            return Err(format!(
                "standardizer input_dim {} != wavelet dim {expected_dim}",
                standardizer.input_dim()
            ));
        }
        let k = standardizer.active_dim();
        if donor.active_dim() != k || acceptor.active_dim() != k {
            return Err("head active_dim mismatch".into());
        }
        let donor_folded = FoldedHead::from_head(&standardizer, &donor);
        let acceptor_folded = FoldedHead::from_head(&standardizer, &acceptor);
        Ok(Self {
            config,
            standardizer,
            donor,
            acceptor,
            donor_folded,
            acceptor_folded,
        })
    }

    #[inline]
    pub fn config(&self) -> &WaveletConfig {
        &self.config
    }
    #[inline]
    pub fn standardizer(&self) -> &FeatureStandardizer {
        &self.standardizer
    }
    #[inline]
    pub fn donor_head(&self) -> &GlmHead {
        &self.donor
    }
    #[inline]
    pub fn acceptor_head(&self) -> &GlmHead {
        &self.acceptor
    }
}

impl PartialEq for FoldedHead {
    fn eq(&self, other: &Self) -> bool {
        self.bias == other.bias
            && self.weights == other.weights
            && self.logit_thresh == other.logit_thresh
    }
}

impl std::fmt::Debug for FoldedHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FoldedHead")
            .field("bias", &self.bias)
            .field("logit_thresh", &self.logit_thresh)
            .finish()
    }
}

impl SpliceModel for GlmModel {
    fn wavelet_config(&self) -> Option<&WaveletConfig> {
        Some(&self.config)
    }

    fn predict_strand(
        &self,
        seqid: &str,
        seq: &PackedSeq,
        strand: Strand,
        extractor: &dyn FeatureExtractor,
    ) -> Vec<PredictedSpliceSite> {
        let n_sites = num_site_positions(seq.len());
        if n_sites == 0 {
            return Vec::new();
        }
        let dim = extractor.dim();
        assert_eq!(dim, self.standardizer.input_dim());
        let heads = [
            (
                SpliceSiteKind::Donor,
                &self.donor_folded,
                self.donor.threshold(),
            ),
            (
                SpliceSiteKind::Acceptor,
                &self.acceptor_folded,
                self.acceptor.threshold(),
            ),
        ];
        (0..n_sites.div_ceil(CHUNK_SITES))
            .into_par_iter()
            .map_init(
                || vec![0.0f64; CHUNK_SITES * dim],
                |raw, chunk_idx| {
                    let start = chunk_idx * CHUNK_SITES;
                    let len = (n_sites - start).min(CHUNK_SITES);
                    extractor.extract_chunk(seq, start, len, strand, &mut raw[..len * dim]);
                    let mut out = Vec::new();
                    for r in 0..len {
                        let row = &raw[r * dim..(r + 1) * dim];
                        for &(kind, folded, thresh) in &heads {
                            let eta = folded.dot(row);
                            if eta >= folded.logit_thresh - EPS {
                                let score = sigmoid(eta);
                                if score >= thresh {
                                    out.push(PredictedSpliceSite {
                                        seqid: seqid.to_owned(),
                                        pos: start + r,
                                        strand,
                                        kind,
                                        score,
                                    });
                                }
                            }
                        }
                    }
                    out
                },
            )
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GlmTrainer {
    max_iters: usize,
}

impl Default for GlmTrainer {
    fn default() -> Self {
        Self::new()
    }
}

impl GlmTrainer {
    pub const fn new() -> Self {
        Self {
            max_iters: DEFAULT_MAX_ITERS,
        }
    }

    pub const fn with_max_iters(max_iters: usize) -> Self {
        Self { max_iters }
    }
}

impl SpliceTrainer for GlmTrainer {
    fn train(
        &self,
        contigs: &[TrainingContig<'_>],
        extractor: &dyn FeatureExtractor,
    ) -> Box<dyn SpliceModel> {
        let dim = extractor.dim();
        let mut tasks = Vec::new();
        let mut masks = [
            Vec::with_capacity(contigs.len()),
            Vec::with_capacity(contigs.len()),
        ];
        let (mut total_sites, mut positives) = (0usize, [0usize; 2]);
        for (ci, contig) in contigs.iter().enumerate() {
            let n = num_site_positions(contig.seq.len());
            total_sites += n;
            for (h, positions) in [&contig.labels.donors, &contig.labels.acceptors]
                .into_iter()
                .enumerate()
            {
                let mut m = vec![false; n];
                for &pos in positions {
                    if pos < n && !m[pos] {
                        m[pos] = true;
                        positives[h] += 1;
                    }
                }
                masks[h].push(m);
            }
            let mut start = 0;
            while start < n {
                let len = (n - start).min(CHUNK_SITES);
                tasks.push(ContigTask {
                    contig_idx: ci,
                    start,
                    len,
                });
                start += len;
            }
        }

        let acc = par_stream_chunks(
            contigs,
            extractor,
            &tasks,
            || MomentAccumulator::new(dim),
            |local, task, raw| {
                for r in 0..task.len {
                    local.push_row(&raw[r * dim..(r + 1) * dim]);
                }
            },
            MomentAccumulator::merge,
        );

        let standardizer = FeatureStandardizer::from_accumulator(acc);
        let active_dim = standardizer.active_dim();

        let states = fit_heads(
            active_dim,
            total_sites,
            &positives,
            self.max_iters,
            |params| {
                let need = [params[0].is_some(), params[1].is_some()];
                if !need[0] && !need[1] {
                    return vec![None, None];
                }
                let (_, _, [d, a]) = par_stream_chunks(
                    contigs,
                    extractor,
                    &tasks,
                    || {
                        (
                            Array2::zeros((CHUNK_SITES, active_dim)),
                            EvalScratch::default(),
                            [
                                need[0].then(|| EvalStats::zeros(active_dim)),
                                need[1].then(|| EvalStats::zeros(active_dim)),
                            ],
                        )
                    },
                    |(z, sc, accs), task, raw| {
                        standardizer.transform_into(raw, task.len, z);
                        for h in 0..2 {
                            if let (Some(p), Some(a)) = (params[h], accs[h].as_mut()) {
                                let labels =
                                    &masks[h][task.contig_idx][task.start..task.start + task.len];
                                accumulate_chunk_stats(p, z.view(), labels, a, sc);
                            }
                        }
                    },
                    |mut x, y| {
                        x.2 = merge_opt_pair(x.2, y.2, EvalStats::merge);
                        x
                    },
                );
                vec![d, a]
            },
        );

        let prov = [
            GlmHead::from_params(active_dim, &states[0].params, 0.5).unwrap(),
            GlmHead::from_params(active_dim, &states[1].params, 0.5).unwrap(),
        ];
        let folded = [
            FoldedHead::from_head(&standardizer, &prov[0]),
            FoldedHead::from_head(&standardizer, &prov[1]),
        ];
        let thresholds = find_dual_thresholds(
            contigs,
            extractor,
            &tasks,
            [&masks[0], &masks[1]],
            [&folded[0], &folded[1]],
            [states[0].degenerate, states[1].degenerate],
        );
        let donor = GlmHead::from_params(active_dim, &states[0].params, thresholds[0]).unwrap();
        let acceptor = GlmHead::from_params(active_dim, &states[1].params, thresholds[1]).unwrap();
        Box::new(
            GlmModel::new(extractor.config().clone(), standardizer, donor, acceptor)
                .expect("consistent trained GlmModel"),
        )
    }
}

fn join_vals<T: ToString>(vals: &[T]) -> String {
    vals.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn join_f64(vals: &[f64]) -> String {
    vals.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn parse_csv<T>(
    raw: &str,
    allow_empty: bool,
    field: &str,
    parse: impl Fn(&str) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return if allow_empty {
            Ok(Vec::new())
        } else {
            Err(format!("empty {field}"))
        };
    }
    trimmed.split(',').map(|s| parse(s.trim())).collect()
}

fn parse_f64(s: &str, field: &str) -> Result<f64, String> {
    let val = s
        .parse::<f64>()
        .map_err(|_| format!("invalid float in {field}: '{s}'"))?;
    val.is_finite()
        .then_some(val)
        .ok_or_else(|| format!("non-finite float in {field}"))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GlmModelStore;

impl GlmModelStore {
    pub fn save_to<W: Write + ?Sized>(
        &self,
        model: &GlmModel,
        writer: &mut W,
        label: &str,
    ) -> Result<(), String> {
        let e = |err: std::io::Error| format!("{label}: {err}");
        let lines = [
            MODEL_MAGIC.to_owned(),
            format!("scales={}", join_vals(&model.config.scales)),
            format!("cycles={}", join_vals(&model.config.cycles)),
            format!("mapping={}", model.config.mapping.as_str()),
            format!("receive={}", model.config.receive),
            format!("input_dim={}", model.standardizer.input_dim()),
            format!(
                "active_cols={}",
                join_vals(model.standardizer.active_cols())
            ),
            format!("means={}", join_f64(model.standardizer.means())),
            format!("inv_stds={}", join_f64(model.standardizer.inv_stds())),
            format!("donor_threshold={:.17e}", model.donor.threshold()),
            format!("donor_params={}", join_f64(&model.donor.to_params())),
            format!("acceptor_threshold={:.17e}", model.acceptor.threshold()),
            format!("acceptor_params={}", join_f64(&model.acceptor.to_params())),
        ];
        for line in lines {
            writeln!(writer, "{line}").map_err(e)?;
        }
        Ok(())
    }

    pub fn load_from<R: BufRead + ?Sized>(
        &self,
        reader: &mut R,
        label: &str,
    ) -> Result<GlmModel, String> {
        let mut lines = reader.lines();
        let first = lines
            .next()
            .ok_or_else(|| format!("{label}: empty model file"))?
            .map_err(|e| format!("{label}: {e}"))?;
        if first.trim() != MODEL_MAGIC {
            return Err(format!("{label}: invalid model header"));
        }
        let mut kv = HashMap::<String, String>::new();
        for line_res in lines {
            let line = line_res.map_err(|e| format!("{label}: {e}"))?;
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let (k, v) = t
                .split_once('=')
                .ok_or_else(|| format!("{label}: malformed line"))?;
            kv.insert(k.trim().to_owned(), v.trim().to_owned());
        }
        let get = |k: &str| {
            kv.get(k)
                .map(String::as_str)
                .ok_or_else(|| format!("{label}: missing field '{k}'"))
        };
        let p_usize = |s: &str, f: &str| {
            s.parse::<usize>()
                .map_err(|_| format!("{label}: invalid {f}"))
        };
        let scales = parse_csv(get("scales")?, false, "scales", |s| p_usize(s, "scales"))?;
        let cycles = parse_csv(get("cycles")?, false, "cycles", |s| p_usize(s, "cycles"))?;
        let mapping = ComplexMapping::parse(get("mapping")?)
            .ok_or_else(|| format!("{label}: invalid mapping"))?;
        let receive = match kv.get("receive") {
            Some(v) => p_usize(v, "receive")?,
            None => DEFAULT_RECEIVE,
        };
        let input_dim = p_usize(get("input_dim")?, "input_dim")?;
        let active_cols = parse_csv(get("active_cols")?, true, "active_cols", |s| {
            p_usize(s, "active_cols")
        })?;
        let means = parse_csv(get("means")?, true, "means", |s| parse_f64(s, "means"))?;
        let inv_stds = parse_csv(get("inv_stds")?, true, "inv_stds", |s| {
            parse_f64(s, "inv_stds")
        })?;
        let std = FeatureStandardizer::new(input_dim, active_cols, means, inv_stds)
            .map_err(|e| format!("{label}: {e}"))?;
        let k = std.active_dim();
        let dt = parse_f64(get("donor_threshold")?, "donor_threshold")?;
        let dp = parse_csv(get("donor_params")?, false, "donor_params", |s| {
            parse_f64(s, "donor_params")
        })?;
        let at = parse_f64(get("acceptor_threshold")?, "acceptor_threshold")?;
        let ap = parse_csv(get("acceptor_params")?, false, "acceptor_params", |s| {
            parse_f64(s, "acceptor_params")
        })?;
        let donor = GlmHead::from_params(k, &dp, dt).map_err(|e| format!("{label}: {e}"))?;
        let acceptor = GlmHead::from_params(k, &ap, at).map_err(|e| format!("{label}: {e}"))?;
        GlmModel::new(
            WaveletConfig {
                scales,
                cycles,
                mapping,
                receive,
            },
            std,
            donor,
            acceptor,
        )
        .map_err(|e| format!("{label}: {e}"))
    }
}

impl ModelStore for GlmModelStore {
    fn save(&self, model: &dyn SpliceModel, path: &Path) -> Result<(), String> {
        let glm = (model as &dyn Any)
            .downcast_ref::<GlmModel>()
            .ok_or_else(|| "unsupported model type for GlmModelStore".to_owned())?;
        TextWriter::with_writer(path, |w, label| self.save_to(glm, w, label))
    }

    fn load(&self, path: &Path) -> Result<Box<dyn SpliceModel>, String> {
        let model = TextReader::with_reader(path, |r, label| self.load_from(r, label))?;
        Ok(Box::new(model))
    }
}
