use std::any::Any;
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::Mutex;

use argmin::core::{CostFunction, Error as ArgminError, Executor, Gradient, State};
use argmin::solver::linesearch::MoreThuenteLineSearch;
use argmin::solver::quasinewton::LBFGS;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rayon::prelude::*;

use crate::annotate::{ModelStore, SpliceModel, SpliceTrainer, TrainingContig};
use crate::io::{TextReader, TextWriter};
use crate::mapping::MappingMode;
use crate::seq::{PackedSeq, Strand};
use crate::site::{PredictedSpliceSite, SpliceSiteKind, num_site_positions};
use crate::wavelet::{FeatureExtractor, WaveletConfig};

const MODEL_MAGIC: &str = "surf-glm-v1";
const CHUNK_SITES: usize = 4096;
const MIN_STD: f64 = 1e-12;
const LBFGS_HISTORY: usize = 10;
const DEFAULT_MAX_ITERS: u64 = 150;
const GRAD_TOL: f64 = 1e-6;
const DEGENERATE_LOGIT: f64 = 30.0;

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
    let y = if label { 1.0 } else { 0.0 };
    logit.max(0.0) - logit * y + (-logit.abs()).exp().ln_1p()
}

pub fn f1_optimal_threshold(probs: &[f64], labels: &[bool]) -> f64 {
    assert_eq!(probs.len(), labels.len());
    let total_pos = labels.iter().filter(|&&y| y).count();
    if total_pos == 0 {
        return 0.5;
    }
    let min_pos_prob = probs
        .iter()
        .zip(labels.iter())
        .filter_map(|(&p, &y)| if y { Some(p) } else { None })
        .fold(f64::INFINITY, f64::min);
    let mut pairs: Vec<(f64, bool)> = probs
        .iter()
        .copied()
        .zip(labels.iter().copied())
        .filter(|&(p, _)| p >= min_pos_prob)
        .collect();
    if pairs.is_empty() {
        return 0.5;
    }
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut best_f1 = -1.0f64;
    let mut best_thresh = pairs[0].0;
    let mut idx = 0usize;
    while idx < pairs.len() {
        let p = pairs[idx].0;
        while idx < pairs.len() && pairs[idx].0.to_bits() == p.to_bits() {
            if pairs[idx].1 {
                tp += 1;
            } else {
                fp += 1;
            }
            idx += 1;
        }
        let denom = (total_pos + tp + fp) as f64;
        let f1 = (2 * tp) as f64 / denom;
        if f1 > best_f1 {
            best_f1 = f1;
            best_thresh = p;
        }
    }
    best_thresh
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
        let n = self.count as f64;
        for j in 0..row.len() {
            let delta = row[j] - self.mean[j];
            self.mean[j] += delta / n;
            let delta2 = row[j] - self.mean[j];
            self.m2[j] += delta * delta2;
        }
    }

    fn merge(mut self, other: Self) -> Self {
        if other.count == 0 {
            return self;
        }
        if self.count == 0 {
            return other;
        }
        let n_a = self.count as f64;
        let n_b = other.count as f64;
        let n_ab = n_a + n_b;
        for j in 0..self.mean.len() {
            let delta = other.mean[j] - self.mean[j];
            self.mean[j] += delta * (n_b / n_ab);
            self.m2[j] += other.m2[j] + delta * delta * (n_a * n_b / n_ab);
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
            match row.to_slice() {
                Some(s) => acc.push_row(s),
                None => {
                    let owned: Vec<f64> = row.iter().copied().collect();
                    acc.push_row(&owned);
                }
            }
        }
        Self::from_accumulator(acc)
    }

    fn from_accumulator(acc: MomentAccumulator) -> Self {
        let input_dim = acc.mean.len();
        if acc.count == 0 {
            return Self {
                input_dim,
                active_cols: Vec::new(),
                means: Vec::new(),
                inv_stds: Vec::new(),
            };
        }
        let n = acc.count as f64;
        let mut active_cols = Vec::new();
        let mut means = Vec::new();
        let mut inv_stds = Vec::new();
        for j in 0..input_dim {
            let std = (acc.m2[j] / n).max(0.0).sqrt();
            if std > MIN_STD {
                active_cols.push(j);
                means.push(acc.mean[j]);
                inv_stds.push(1.0 / std);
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

    pub fn transform_batch(&self, raw: ArrayView2<'_, f64>) -> Array2<f64> {
        assert_eq!(raw.ncols(), self.input_dim);
        let n = raw.nrows();
        let k = self.active_cols.len();
        let mut out = Array2::<f64>::zeros((n, k));
        for i in 0..n {
            for (idx, &col) in self.active_cols.iter().enumerate() {
                out[(i, idx)] = (raw[(i, col)] - self.means[idx]) * self.inv_stds[idx];
            }
        }
        out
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
        let expected = 1 + active_dim;
        if params.len() != expected {
            return Err(format!(
                "expected {expected} head params (active_dim={active_dim}), got {}",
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
        let mut out = Vec::with_capacity(1 + self.weights.len());
        out.push(self.bias);
        out.extend(self.weights.iter().copied());
        out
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
    pub fn active_dim(&self) -> usize {
        self.weights.len()
    }

    pub fn logits_batch(&self, z: ArrayView2<'_, f64>) -> Array1<f64> {
        assert_eq!(z.ncols(), self.weights.len());
        let n = z.nrows();
        if self.weights.is_empty() {
            return Array1::from_elem(n, self.bias);
        }
        let mut eta = z.dot(&self.weights);
        eta += self.bias;
        eta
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
        assert_eq!(z.nrows(), labels.len());
        assert_eq!(z.ncols(), active_dim);
        assert_eq!(params.len(), 1 + active_dim);
        let n = z.nrows();
        let mut grad = vec![0.0f64; params.len()];
        if n == 0 {
            return (0.0, grad);
        }
        let bias = params[0];
        let w = ArrayView1::from(&params[1..]);
        let eta = if active_dim == 0 {
            Array1::from_elem(n, bias)
        } else {
            let mut lin = z.dot(&w);
            lin += bias;
            lin
        };
        let mut loss = 0.0f64;
        let mut r = Array1::<f64>::zeros(n);
        for i in 0..n {
            loss += binary_cross_entropy(eta[i], labels[i]);
            let y = if labels[i] { 1.0 } else { 0.0 };
            let diff = sigmoid(eta[i]) - y;
            r[i] = diff;
            grad[0] += diff;
        }
        if active_dim > 0 {
            let gw = z.t().dot(&r);
            for c in 0..active_dim {
                grad[1 + c] += gw[c];
            }
        }
        (loss, grad)
    }
}

pub trait StandardizedSource: Sync {
    fn total_sites(&self) -> usize;
    fn num_positives(&self) -> usize;
    fn sum_loss_and_grad(&self, active_dim: usize, params: &[f64]) -> (f64, Vec<f64>);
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
        let positives = labels.iter().filter(|&&y| y).count();
        Self {
            z,
            labels,
            positives,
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

    fn sum_loss_and_grad(&self, active_dim: usize, params: &[f64]) -> (f64, Vec<f64>) {
        GlmHead::loss_and_grad_batch(active_dim, params, self.z, self.labels)
    }

    fn collect_probs_and_labels(&self, head: &GlmHead) -> (Vec<f64>, Vec<bool>) {
        let probs = head.probs_batch(self.z).to_vec();
        (probs, self.labels.to_vec())
    }
}

struct ContigTask {
    contig_idx: usize,
    start: usize,
    len: usize,
}

struct StreamingContigSource<'a> {
    contigs: &'a [TrainingContig<'a>],
    extractor: &'a dyn FeatureExtractor,
    standardizer: &'a FeatureStandardizer,
    masks: &'a [Vec<bool>],
    tasks: &'a [ContigTask],
    total_sites: usize,
    positives: usize,
}

impl<'a> StreamingContigSource<'a> {
    fn extract_standardized_chunk(&self, task: &ContigTask) -> Array2<f64> {
        let dim = self.extractor.dim();
        let seq = self.contigs[task.contig_idx].seq;
        let mut raw = Array2::<f64>::zeros((task.len, dim));
        for row_idx in 0..task.len {
            let site_pos = task.start + row_idx;
            let dst = raw.row_mut(row_idx).into_slice().expect("contiguous row");
            self.extractor
                .extract_site(seq, site_pos, Strand::Plus, dst);
        }
        self.standardizer.transform_batch(raw.view())
    }
}

impl StandardizedSource for StreamingContigSource<'_> {
    fn total_sites(&self) -> usize {
        self.total_sites
    }

    fn num_positives(&self) -> usize {
        self.positives
    }

    fn sum_loss_and_grad(&self, active_dim: usize, params: &[f64]) -> (f64, Vec<f64>) {
        let n_params = 1 + active_dim;
        self.tasks
            .par_iter()
            .map(|task| {
                let z = self.extract_standardized_chunk(task);
                let labels = &self.masks[task.contig_idx][task.start..task.start + task.len];
                GlmHead::loss_and_grad_batch(active_dim, params, z.view(), labels)
            })
            .reduce(
                || (0.0f64, vec![0.0f64; n_params]),
                |(loss_a, mut grad_a), (loss_b, grad_b)| {
                    for (ga, gb) in grad_a.iter_mut().zip(grad_b.iter()) {
                        *ga += *gb;
                    }
                    (loss_a + loss_b, grad_a)
                },
            )
    }

    fn collect_probs_and_labels(&self, head: &GlmHead) -> (Vec<f64>, Vec<bool>) {
        let chunks: Vec<(Vec<f64>, Vec<bool>)> = self
            .tasks
            .par_iter()
            .map(|task| {
                let z = self.extract_standardized_chunk(task);
                let probs = head.probs_batch(z.view()).to_vec();
                let labels =
                    self.masks[task.contig_idx][task.start..task.start + task.len].to_vec();
                (probs, labels)
            })
            .collect();
        let mut all_probs = Vec::with_capacity(self.total_sites);
        let mut all_labels = Vec::with_capacity(self.total_sites);
        for (p, l) in chunks {
            all_probs.extend(p);
            all_labels.extend(l);
        }
        (all_probs, all_labels)
    }
}

struct EvalCache {
    last: Option<(Vec<f64>, f64, Vec<f64>)>,
    best: Option<(f64, Vec<f64>)>,
}

struct LbfgsProblem<'a> {
    active_dim: usize,
    source: &'a dyn StandardizedSource,
    cache: Mutex<EvalCache>,
}

impl<'a> LbfgsProblem<'a> {
    fn new(active_dim: usize, source: &'a dyn StandardizedSource) -> Self {
        Self {
            active_dim,
            source,
            cache: Mutex::new(EvalCache {
                last: None,
                best: None,
            }),
        }
    }

    fn eval(&self, param: &[f64]) -> (f64, Vec<f64>) {
        {
            let guard = self.cache.lock().unwrap();
            if let Some((ref p, cost, ref grad)) = guard.last
                && p == param
            {
                return (cost, grad.clone());
            }
        }
        let n = self.source.total_sites() as f64;
        let inv_n = 1.0 / n;
        let (raw_loss, mut grad) = self.source.sum_loss_and_grad(self.active_dim, param);
        let mut reg_sq = 0.0f64;
        grad[0] *= inv_n;
        for j in 1..param.len() {
            reg_sq += param[j] * param[j];
            grad[j] = (grad[j] + param[j]) * inv_n;
        }
        let cost = (raw_loss + 0.5 * reg_sq) * inv_n;
        let mut guard = self.cache.lock().unwrap();
        if cost.is_finite() {
            let replace_best = match guard.best {
                None => true,
                Some((best_cost, _)) => cost < best_cost,
            };
            if replace_best {
                guard.best = Some((cost, param.to_vec()));
            }
        }
        guard.last = Some((param.to_vec(), cost, grad.clone()));
        (cost, grad)
    }
}

impl CostFunction for LbfgsProblem<'_> {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, param: &Self::Param) -> Result<Self::Output, ArgminError> {
        Ok(self.eval(param).0)
    }
}

impl Gradient for LbfgsProblem<'_> {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;

    fn gradient(&self, param: &Self::Param) -> Result<Self::Gradient, ArgminError> {
        Ok(self.eval(param).1)
    }
}

pub fn fit_head_from_source(
    active_dim: usize,
    source: &dyn StandardizedSource,
    max_iters: u64,
) -> GlmHead {
    let n_sites = source.total_sites();
    let n_pos = source.num_positives();
    let n_params = 1 + active_dim;
    if n_sites == 0 || n_pos == 0 {
        let mut params = vec![0.0; n_params];
        params[0] = -DEGENERATE_LOGIT;
        return GlmHead::from_params(active_dim, &params, 0.5).unwrap();
    }
    if n_pos >= n_sites {
        let mut params = vec![0.0; n_params];
        params[0] = DEGENERATE_LOGIT;
        return GlmHead::from_params(active_dim, &params, 0.5).unwrap();
    }
    let mut init_param = vec![0.0; n_params];
    let p0 = (n_pos as f64) / (n_sites as f64);
    init_param[0] = (p0 / (1.0 - p0)).ln();

    let problem = LbfgsProblem::new(active_dim, source);
    let _ = problem.eval(&init_param);
    let linesearch = MoreThuenteLineSearch::new();
    let solver = LBFGS::new(linesearch, LBFGS_HISTORY)
        .with_tolerance_grad(GRAD_TOL)
        .expect("valid gradient tolerance");
    let run_res = Executor::new(problem, solver)
        .configure(|state| state.param(init_param.clone()).max_iters(max_iters))
        .run();

    let best_params = match run_res {
        Ok(res) => {
            let state_best = res.state().get_best_param().cloned();
            let state_cost = res.state().get_best_cost();
            let cache_best = res.problem().problem.as_ref().and_then(|prob| {
                prob.cache
                    .lock()
                    .unwrap()
                    .best
                    .as_ref()
                    .map(|(c, v)| (*c, v.clone()))
            });
            match (state_best, cache_best) {
                (Some(sp), Some((cc, cp))) => {
                    if cc < state_cost {
                        cp
                    } else {
                        sp
                    }
                }
                (Some(sp), None) => sp,
                (None, Some((_, cp))) => cp,
                (None, None) => init_param,
            }
        }
        Err(_) => init_param,
    };

    let provisional = GlmHead::from_params(active_dim, &best_params, 0.5).unwrap();
    let (probs, labels) = source.collect_probs_and_labels(&provisional);
    let threshold = f1_optimal_threshold(&probs, &labels);
    GlmHead::from_params(active_dim, &best_params, threshold).unwrap()
}

pub fn fit_head_matrix(z: ArrayView2<'_, f64>, labels: &[bool], max_iters: u64) -> GlmHead {
    let source = MatrixSource::new(z, labels);
    fit_head_from_source(z.ncols(), &source, max_iters)
}

#[derive(Clone, Debug, PartialEq)]
pub struct GlmModel {
    config: WaveletConfig,
    standardizer: FeatureStandardizer,
    donor: GlmHead,
    acceptor: GlmHead,
}

impl GlmModel {
    pub fn new(
        config: WaveletConfig,
        standardizer: FeatureStandardizer,
        donor: GlmHead,
        acceptor: GlmHead,
    ) -> Result<Self, String> {
        config.validate()?;
        let expected_dim = config.valid_pairs().len() * config.mapping.channels() * 2;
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
        Ok(Self {
            config,
            standardizer,
            donor,
            acceptor,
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
        let n_chunks = n_sites.div_ceil(CHUNK_SITES);
        let chunk_preds: Vec<Vec<PredictedSpliceSite>> = (0..n_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let start = chunk_idx * CHUNK_SITES;
                let len = (n_sites - start).min(CHUNK_SITES);
                let mut raw = Array2::<f64>::zeros((len, dim));
                for r in 0..len {
                    let dst = raw.row_mut(r).into_slice().expect("contiguous row");
                    extractor.extract_site(seq, start + r, strand, dst);
                }
                let z = self.standardizer.transform_batch(raw.view());
                let d_probs = self.donor.probs_batch(z.view());
                let a_probs = self.acceptor.probs_batch(z.view());
                let d_thresh = self.donor.threshold();
                let a_thresh = self.acceptor.threshold();
                let mut out = Vec::new();
                for r in 0..len {
                    let pos = start + r;
                    if d_probs[r] >= d_thresh {
                        out.push(PredictedSpliceSite {
                            seqid: seqid.to_owned(),
                            pos,
                            strand,
                            kind: SpliceSiteKind::Donor,
                            score: d_probs[r],
                        });
                    }
                    if a_probs[r] >= a_thresh {
                        out.push(PredictedSpliceSite {
                            seqid: seqid.to_owned(),
                            pos,
                            strand,
                            kind: SpliceSiteKind::Acceptor,
                            score: a_probs[r],
                        });
                    }
                }
                out
            })
            .collect();
        let total_pred: usize = chunk_preds.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total_pred);
        for chunk in chunk_preds {
            all.extend(chunk);
        }
        all
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GlmTrainer {
    max_iters: u64,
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

    pub const fn with_max_iters(max_iters: u64) -> Self {
        Self { max_iters }
    }
}

impl SpliceTrainer for GlmTrainer {
    fn train(
        &self,
        plus_contigs: &[TrainingContig<'_>],
        extractor: &dyn FeatureExtractor,
    ) -> Box<dyn SpliceModel> {
        let dim = extractor.dim();
        let mut tasks = Vec::new();
        let mut donor_masks = Vec::with_capacity(plus_contigs.len());
        let mut acceptor_masks = Vec::with_capacity(plus_contigs.len());
        let mut total_sites = 0usize;
        let mut total_donors = 0usize;
        let mut total_acceptors = 0usize;

        for (contig_idx, contig) in plus_contigs.iter().enumerate() {
            let n_sites = num_site_positions(contig.seq.len());
            total_sites += n_sites;
            let mut d_mask = vec![false; n_sites];
            for &pos in &contig.labels.donors {
                if pos < n_sites && !d_mask[pos] {
                    d_mask[pos] = true;
                    total_donors += 1;
                }
            }
            let mut a_mask = vec![false; n_sites];
            for &pos in &contig.labels.acceptors {
                if pos < n_sites && !a_mask[pos] {
                    a_mask[pos] = true;
                    total_acceptors += 1;
                }
            }
            donor_masks.push(d_mask);
            acceptor_masks.push(a_mask);
            let mut start = 0usize;
            while start < n_sites {
                let len = (n_sites - start).min(CHUNK_SITES);
                tasks.push(ContigTask {
                    contig_idx,
                    start,
                    len,
                });
                start += len;
            }
        }

        let acc = tasks
            .par_iter()
            .map(|task| {
                let mut local = MomentAccumulator::new(dim);
                let mut buf = vec![0.0f64; dim];
                let seq = plus_contigs[task.contig_idx].seq;
                for offset in 0..task.len {
                    extractor.extract_site(seq, task.start + offset, Strand::Plus, &mut buf);
                    local.push_row(&buf);
                }
                local
            })
            .reduce(|| MomentAccumulator::new(dim), MomentAccumulator::merge);

        let standardizer = FeatureStandardizer::from_accumulator(acc);
        let active_dim = standardizer.active_dim();

        let donor_source = StreamingContigSource {
            contigs: plus_contigs,
            extractor,
            standardizer: &standardizer,
            masks: &donor_masks,
            tasks: &tasks,
            total_sites,
            positives: total_donors,
        };
        let donor = fit_head_from_source(active_dim, &donor_source, self.max_iters);

        let acceptor_source = StreamingContigSource {
            contigs: plus_contigs,
            extractor,
            standardizer: &standardizer,
            masks: &acceptor_masks,
            tasks: &tasks,
            total_sites,
            positives: total_acceptors,
        };
        let acceptor = fit_head_from_source(active_dim, &acceptor_source, self.max_iters);

        let model = GlmModel::new(extractor.config().clone(), standardizer, donor, acceptor)
            .expect("consistent trained GlmModel");
        Box::new(model)
    }
}

fn join_usize(vals: &[usize]) -> String {
    vals.iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn join_f64(vals: &[f64]) -> String {
    vals.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn parse_csv_usize(raw: &str, allow_empty: bool, field: &str) -> Result<Vec<usize>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        if allow_empty {
            return Ok(Vec::new());
        }
        return Err(format!("empty {field}"));
    }
    trimmed
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid usize in {field}: '{s}'"))
        })
        .collect()
}

fn parse_csv_f64(raw: &str, allow_empty: bool, field: &str) -> Result<Vec<f64>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        if allow_empty {
            return Ok(Vec::new());
        }
        return Err(format!("empty {field}"));
    }
    trimmed
        .split(',')
        .map(|s| {
            let val = s
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("invalid float in {field}: '{s}'"))?;
            if !val.is_finite() {
                return Err(format!("non-finite float in {field}"));
            }
            Ok(val)
        })
        .collect()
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
        let map_err = |e: std::io::Error| format!("{label}: {e}");
        writeln!(writer, "{MODEL_MAGIC}").map_err(map_err)?;
        writeln!(writer, "scales={}", join_usize(&model.config.scales)).map_err(map_err)?;
        writeln!(writer, "cycles={}", join_usize(&model.config.cycles)).map_err(map_err)?;
        writeln!(writer, "mapping={}", model.config.mapping.as_str()).map_err(map_err)?;
        writeln!(writer, "input_dim={}", model.standardizer.input_dim()).map_err(map_err)?;
        writeln!(
            writer,
            "active_cols={}",
            join_usize(model.standardizer.active_cols())
        )
        .map_err(map_err)?;
        writeln!(writer, "means={}", join_f64(model.standardizer.means())).map_err(map_err)?;
        writeln!(
            writer,
            "inv_stds={}",
            join_f64(model.standardizer.inv_stds())
        )
        .map_err(map_err)?;
        writeln!(writer, "donor_threshold={:.17e}", model.donor.threshold()).map_err(map_err)?;
        writeln!(
            writer,
            "donor_params={}",
            join_f64(&model.donor.to_params())
        )
        .map_err(map_err)?;
        writeln!(
            writer,
            "acceptor_threshold={:.17e}",
            model.acceptor.threshold()
        )
        .map_err(map_err)?;
        writeln!(
            writer,
            "acceptor_params={}",
            join_f64(&model.acceptor.to_params())
        )
        .map_err(map_err)?;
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
        let mut kv = std::collections::HashMap::<String, String>::new();
        for line_res in lines {
            let line = line_res.map_err(|e| format!("{label}: {e}"))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (k, v) = trimmed
                .split_once('=')
                .ok_or_else(|| format!("{label}: malformed line"))?;
            kv.insert(k.trim().to_owned(), v.trim().to_owned());
        }
        let get = |key: &str| -> Result<&str, String> {
            kv.get(key)
                .map(String::as_str)
                .ok_or_else(|| format!("{label}: missing field '{key}'"))
        };
        let scales = parse_csv_usize(get("scales")?, false, "scales")?;
        let cycles = parse_csv_usize(get("cycles")?, false, "cycles")?;
        let mapping = MappingMode::parse(get("mapping")?)
            .ok_or_else(|| format!("{label}: invalid mapping"))?;
        let input_dim = get("input_dim")?
            .parse::<usize>()
            .map_err(|_| format!("{label}: invalid input_dim"))?;
        let active_cols = parse_csv_usize(get("active_cols")?, true, "active_cols")?;
        let means = parse_csv_f64(get("means")?, true, "means")?;
        let inv_stds = parse_csv_f64(get("inv_stds")?, true, "inv_stds")?;
        let standardizer = FeatureStandardizer::new(input_dim, active_cols, means, inv_stds)
            .map_err(|e| format!("{label}: {e}"))?;
        let active_dim = standardizer.active_dim();
        let donor_thresh = get("donor_threshold")?
            .parse::<f64>()
            .map_err(|_| format!("{label}: invalid donor_threshold"))?;
        let donor_params = parse_csv_f64(get("donor_params")?, false, "donor_params")?;
        let donor = GlmHead::from_params(active_dim, &donor_params, donor_thresh)
            .map_err(|e| format!("{label}: {e}"))?;
        let acceptor_thresh = get("acceptor_threshold")?
            .parse::<f64>()
            .map_err(|_| format!("{label}: invalid acceptor_threshold"))?;
        let acceptor_params = parse_csv_f64(get("acceptor_params")?, false, "acceptor_params")?;
        let acceptor = GlmHead::from_params(active_dim, &acceptor_params, acceptor_thresh)
            .map_err(|e| format!("{label}: {e}"))?;
        let config = WaveletConfig {
            scales,
            cycles,
            mapping,
        };
        GlmModel::new(config, standardizer, donor, acceptor).map_err(|e| format!("{label}: {e}"))
    }
}

impl ModelStore for GlmModelStore {
    fn save(&self, model: &dyn SpliceModel, path: &Path) -> Result<(), String> {
        let glm = (model as &dyn Any)
            .downcast_ref::<GlmModel>()
            .ok_or_else(|| "unsupported model type for GlmModelStore".to_owned())?;
        let label = path.display().to_string();
        let mut writer = TextWriter::create(path).map_err(|e| format!("{label}: {e}"))?;
        self.save_to(glm, writer.writer(), &label)?;
        writer.finish().map_err(|e| format!("{label}: {e}"))
    }

    fn load(&self, path: &Path) -> Result<Box<dyn SpliceModel>, String> {
        let label = path.display().to_string();
        let mut reader = TextReader::open(path).map_err(|e| format!("{label}: {e}"))?;
        let model = self.load_from(reader.reader(), &label)?;
        reader.finish().map_err(|e| format!("{label}: {e}"))?;
        Ok(Box::new(model))
    }
}
