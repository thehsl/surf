use std::any::Any;
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;

use ndarray::{Array1, Array2, ArrayView2, Axis};
use rayon::prelude::*;

use crate::annotate::{SpliceModel, SpliceTrainer, TrainingContig};
use crate::bed::{PredictedSpliceSite, SpliceSiteKind};
use crate::io::{with_reader, with_writer};
use crate::seq::{PackedSeq, Strand, num_site_positions};
use crate::wavelet::{FeatureExtractor, NUM_MAPPINGS, WaveletConfig};

const MAGIC: &str = "surf-mlp-v1";
const HIDDEN: usize = 16;
const EPOCHS: usize = 12;
const MIN_STEPS: usize = 200;
const CHUNK: usize = 2048;
const BLOCKS_PER_BUF: usize = 128;
const BATCH: usize = 8192;
const GRAD_CHUNK: usize = 1024;
const LR_MAX: f64 = 3e-3;
const LR_MIN: f64 = 1e-4;
const WD: f64 = 1e-2;
const DEGEN_LOGIT: f64 = 30.0;
const EPS: f64 = 1e-12;
const GELU_C: f64 = 0.797_884_560_802_865_4;
const GELU_K: f64 = 0.044_715;

type Task = (usize, usize, usize);
type Masks = [Vec<Vec<bool>>; 2];
type Weights = (Array2<f64>, Array1<f64>, Array2<f64>, Array1<f64>);

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn gelu(z: f64) -> f64 {
    0.5 * z * (1.0 + (GELU_C * (z + GELU_K * z * z * z)).tanh())
}

#[inline]
fn gelu_grad(z: f64) -> f64 {
    let z2 = z * z;
    let t = (GELU_C * (z + GELU_K * z * z2)).tanh();
    0.5 * (1.0 + t + z * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * GELU_K * z2))
}

fn rng_u64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rng_normal(s: &mut u64) -> f64 {
    let u1 = (((rng_u64(s) >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)).max(1e-30);
    let u2 = ((rng_u64(s) >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn shuffle<T>(s: &mut u64, v: &mut [T]) {
    for i in (1..v.len()).rev() {
        let j = (rng_u64(s) as usize) % (i + 1);
        v.swap(i, j);
    }
}

fn f1_threshold(pairs: &mut [(f64, bool)]) -> f64 {
    let total_pos = pairs.iter().filter(|x| x.1).count();
    if total_pos == 0 {
        return 0.5;
    }
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let (mut tp, mut fp, mut best_f1, mut best_t, mut i) = (0usize, 0usize, -1.0f64, 0.5, 0);
    while i < pairs.len() {
        let v = pairs[i].0;
        while i < pairs.len() && pairs[i].0.to_bits() == v.to_bits() {
            if pairs[i].1 {
                tp += 1;
            } else {
                fp += 1;
            }
            i += 1;
        }
        let f1 = (2 * tp) as f64 / (total_pos + tp + fp) as f64;
        if f1 > best_f1 {
            (best_f1, best_t) = (f1, v);
        }
    }
    best_t
}

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    config: WaveletConfig,
    w1: Array2<f64>,
    b1: Array1<f64>,
    w2: Array2<f64>,
    b2: Array1<f64>,
    thresholds: [f64; 2],
    logit_thresholds: [f64; 2],
}

fn build_model(config: WaveletConfig, w: Weights, thresholds: [f64; 2]) -> Result<Model, String> {
    config.validate()?;
    let (w1, b1, w2, b2) = w;
    let dim = config.valid_pairs().len() * 2 * NUM_MAPPINGS;
    let h = b1.len();
    if h == 0
        || w1.dim() != (dim, h)
        || w2.dim() != (h, 2)
        || b2.len() != 2
        || w1
            .iter()
            .chain(&b1)
            .chain(&w2)
            .chain(&b2)
            .any(|v| !v.is_finite())
        || thresholds.iter().any(|v| !v.is_finite())
    {
        return Err("invalid MLP model parameters".into());
    }
    let logit_thresholds = thresholds.map(|t| {
        if t <= 0.0 {
            f64::NEG_INFINITY
        } else if t >= 1.0 {
            f64::INFINITY
        } else {
            (t / (1.0 - t)).ln()
        }
    });
    Ok(Model {
        config,
        w1,
        b1,
        w2,
        b2,
        thresholds,
        logit_thresholds,
    })
}

fn forward_raw(m: &Model, raw: &[f64], rows: usize) -> Array2<f64> {
    let x = ArrayView2::from_shape((rows, m.w1.nrows()), raw).unwrap();
    let mut h = x.dot(&m.w1);
    h += &m.b1;
    h.mapv_inplace(gelu);
    let mut logits = h.dot(&m.w2);
    logits += &m.b2;
    logits
}

impl SpliceModel for Model {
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
        let dim = extractor.dim();
        let kinds = [SpliceSiteKind::Donor, SpliceSiteKind::Acceptor];
        (0..n_sites.div_ceil(CHUNK))
            .into_par_iter()
            .map_init(
                || vec![0.0f64; CHUNK * dim],
                |raw, ci| {
                    let start = ci * CHUNK;
                    let len = (n_sites - start).min(CHUNK);
                    extractor.extract_chunk(seq, start, len, strand, &mut raw[..len * dim]);
                    let logits = forward_raw(self, &raw[..len * dim], len);
                    let mut out = Vec::new();
                    for r in 0..len {
                        for h in 0..2 {
                            let eta = logits[(r, h)];
                            if eta >= self.logit_thresholds[h] - EPS {
                                let score = sigmoid(eta);
                                if score >= self.thresholds[h] {
                                    out.push(PredictedSpliceSite {
                                        seqid: seqid.to_owned(),
                                        pos: start + r,
                                        strand,
                                        kind: kinds[h],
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

fn prepare_tasks(contigs: &[TrainingContig<'_>]) -> (Vec<Task>, Masks, usize, [usize; 2]) {
    let mut tasks = Vec::new();
    let mut masks = [Vec::new(), Vec::new()];
    let (mut total, mut pos) = (0usize, [0usize; 2]);
    for (ci, c) in contigs.iter().enumerate() {
        let n = num_site_positions(c.seq.len());
        total += n;
        for (h, ps) in [&c.labels.donors, &c.labels.acceptors]
            .into_iter()
            .enumerate()
        {
            let mut m = vec![false; n];
            for &p in ps {
                if p < n && !m[p] {
                    m[p] = true;
                    pos[h] += 1;
                }
            }
            masks[h].push(m);
        }
        for start in (0..n).step_by(CHUNK) {
            tasks.push((ci, start, (n - start).min(CHUNK)));
        }
    }
    (tasks, masks, total, pos)
}

fn compute_stats(
    contigs: &[TrainingContig<'_>],
    extractor: &dyn FeatureExtractor,
    tasks: &[Task],
    total: usize,
) -> (Vec<f64>, Vec<f64>) {
    let dim = extractor.dim();
    let (s1, s2) = tasks
        .par_iter()
        .fold(
            || (vec![0.0f64; CHUNK * dim], vec![0.0; dim], vec![0.0; dim]),
            |(mut raw, mut a1, mut a2), &(ci, start, len)| {
                extractor.extract_chunk(
                    contigs[ci].seq,
                    start,
                    len,
                    contigs[ci].strand,
                    &mut raw[..len * dim],
                );
                for row in raw[..len * dim].chunks_exact(dim) {
                    for j in 0..dim {
                        a1[j] += row[j];
                        a2[j] += row[j] * row[j];
                    }
                }
                (raw, a1, a2)
            },
        )
        .map(|(_, a1, a2)| (a1, a2))
        .reduce(
            || (vec![0.0; dim], vec![0.0; dim]),
            |(mut a1, mut a2), (b1, b2)| {
                for j in 0..dim {
                    a1[j] += b1[j];
                    a2[j] += b2[j];
                }
                (a1, a2)
            },
        );
    let nf = total.max(1) as f64;
    let means: Vec<f64> = s1.iter().map(|&v| v / nf).collect();
    let inv_stds: Vec<f64> = s2
        .iter()
        .zip(&means)
        .map(|(&q, &m)| {
            let sd = (q / nf - m * m).max(0.0).sqrt();
            if total > 0 && sd > EPS { 1.0 / sd } else { 0.0 }
        })
        .collect();
    (means, inv_stds)
}

fn init_weights(dim: usize, total: usize, pos: [usize; 2]) -> Weights {
    let mut seed = 42u64;
    let w1 = Array2::from_shape_fn((dim, HIDDEN), |_| {
        rng_normal(&mut seed) * (2.0 / dim.max(1) as f64).sqrt()
    });
    let b1 = Array1::zeros(HIDDEN);
    let w2 = Array2::from_shape_fn((HIDDEN, 2), |_| {
        rng_normal(&mut seed) * (1.0 / HIDDEN as f64).sqrt()
    });
    let b2 = Array1::from_vec(
        [0, 1]
            .map(|h| {
                if total == 0 || pos[h] == 0 {
                    -DEGEN_LOGIT
                } else if pos[h] >= total {
                    DEGEN_LOGIT
                } else {
                    let p = pos[h] as f64 / total as f64;
                    (p / (1.0 - p)).ln().clamp(-DEGEN_LOGIT, DEGEN_LOGIT)
                }
            })
            .to_vec(),
    );
    (w1, b1, w2, b2)
}

fn extract_buffer(
    contigs: &[TrainingContig<'_>],
    extractor: &dyn FeatureExtractor,
    tasks: &[Task],
    grp: &[usize],
    masks: &Masks,
    stats: (&[f64], &[f64]),
) -> (Vec<f32>, Vec<[bool; 2]>) {
    let dim = extractor.dim();
    let (means, inv_stds) = stats;
    let blocks: Vec<(Vec<f32>, Vec<[bool; 2]>)> = grp
        .par_iter()
        .map_init(
            || vec![0.0f64; CHUNK * dim],
            |raw, &ti| {
                let (ci, start, len) = tasks[ti];
                extractor.extract_chunk(
                    contigs[ci].seq,
                    start,
                    len,
                    contigs[ci].strand,
                    &mut raw[..len * dim],
                );
                let mut xf = vec![0.0f32; len * dim];
                for r in 0..len {
                    for j in 0..dim {
                        xf[r * dim + j] = ((raw[r * dim + j] - means[j]) * inv_stds[j]) as f32;
                    }
                }
                let yf = (0..len)
                    .map(|r| [masks[0][ci][start + r], masks[1][ci][start + r]])
                    .collect();
                (xf, yf)
            },
        )
        .collect();
    let n: usize = blocks.iter().map(|b| b.1.len()).sum();
    let (mut xb, mut yb) = (Vec::with_capacity(n * dim), Vec::with_capacity(n));
    for (xf, yf) in blocks {
        xb.extend_from_slice(&xf);
        yb.extend_from_slice(&yf);
    }
    (xb, yb)
}

fn step_minibatch(
    w: &mut Weights,
    adam: &mut ([Vec<f64>; 4], [Vec<f64>; 4], usize),
    buf: (&[f32], &[[bool; 2]]),
    batch: &[usize],
    total_steps: usize,
) {
    let (xb, yb) = buf;
    let dim = w.0.nrows();
    let inv_bs = 1.0 / batch.len() as f64;
    let (gw1, gb1, gw2, gb2) = batch
        .par_chunks(GRAD_CHUNK)
        .map(|sub| {
            let z =
                Array2::from_shape_fn((sub.len(), dim), |(r, j)| f64::from(xb[sub[r] * dim + j]));
            let mut pre = z.dot(&w.0);
            pre += &w.1;
            let act = pre.mapv(gelu);
            let mut logits = act.dot(&w.2);
            logits += &w.3;
            let mut d_out = Array2::zeros((sub.len(), 2));
            for (r, &idx) in sub.iter().enumerate() {
                for c in 0..2 {
                    d_out[(r, c)] =
                        (sigmoid(logits[(r, c)]) - f64::from(u8::from(yb[idx][c]))) * inv_bs;
                }
            }
            let dw2 = act.t().dot(&d_out);
            let db2 = d_out.sum_axis(Axis(0));
            let mut d_h = d_out.dot(&w.2.t());
            d_h.zip_mut_with(&pre, |dh, &p| *dh *= gelu_grad(p));
            (z.t().dot(&d_h), d_h.sum_axis(Axis(0)), dw2, db2)
        })
        .reduce(
            || {
                (
                    Array2::zeros((dim, HIDDEN)),
                    Array1::zeros(HIDDEN),
                    Array2::zeros((HIDDEN, 2)),
                    Array1::zeros(2),
                )
            },
            |mut a, b| {
                a.0 += &b.0;
                a.1 += &b.1;
                a.2 += &b.2;
                a.3 += &b.3;
                a
            },
        );
    let lr = LR_MIN
        + 0.5
            * (LR_MAX - LR_MIN)
            * (1.0 + (std::f64::consts::PI * adam.2 as f64 / total_steps.max(1) as f64).cos());
    adam.2 += 1;
    let bc1 = 1.0 - 0.9_f64.powi(adam.2 as i32);
    let bc2 = 1.0 - 0.999_f64.powi(adam.2 as i32);
    let params = [
        w.0.as_slice_mut().unwrap(),
        w.1.as_slice_mut().unwrap(),
        w.2.as_slice_mut().unwrap(),
        w.3.as_slice_mut().unwrap(),
    ];
    let grads = [
        gw1.as_slice().unwrap(),
        gb1.as_slice().unwrap(),
        gw2.as_slice().unwrap(),
        gb2.as_slice().unwrap(),
    ];
    for (k, (p, g)) in params.into_iter().zip(grads).enumerate() {
        let decay = if k % 2 == 0 { WD } else { 0.0 };
        for i in 0..p.len() {
            adam.0[k][i] = 0.9 * adam.0[k][i] + 0.1 * g[i];
            adam.1[k][i] = 0.999 * adam.1[k][i] + 0.001 * g[i] * g[i];
            p[i] = p[i] * (1.0 - lr * decay)
                - lr * (adam.0[k][i] / bc1) / ((adam.1[k][i] / bc2).sqrt() + 1e-8);
        }
    }
}

fn find_thresholds(
    prov: &Model,
    contigs: &[TrainingContig<'_>],
    extractor: &dyn FeatureExtractor,
    tasks: &[Task],
    masks: &Masks,
    degen: [bool; 2],
) -> [f64; 2] {
    let dim = extractor.dim();
    let mut cands = tasks
        .par_iter()
        .fold(
            || (vec![0.0f64; CHUNK * dim], [Vec::new(), Vec::new()]),
            |(mut raw, mut acc), &(ci, start, len)| {
                extractor.extract_chunk(
                    contigs[ci].seq,
                    start,
                    len,
                    contigs[ci].strand,
                    &mut raw[..len * dim],
                );
                let logits = forward_raw(prov, &raw[..len * dim], len);
                for r in 0..len {
                    for h in 0..2 {
                        if !degen[h] {
                            let y = masks[h][ci][start + r];
                            let p = sigmoid(logits[(r, h)]);
                            if y || p >= 0.01 {
                                acc[h].push((p, y));
                            }
                        }
                    }
                }
                (raw, acc)
            },
        )
        .map(|(_, acc)| acc)
        .reduce(
            || [Vec::new(), Vec::new()],
            |mut a, [b0, b1]| {
                a[0].extend(b0);
                a[1].extend(b1);
                a
            },
        );
    [0, 1].map(|h| {
        if degen[h] {
            0.5
        } else {
            f1_threshold(&mut cands[h])
        }
    })
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Trainer;

impl SpliceTrainer for Trainer {
    fn train(
        &self,
        contigs: &[TrainingContig<'_>],
        extractor: &dyn FeatureExtractor,
    ) -> Box<dyn SpliceModel> {
        let dim = extractor.dim();
        let (tasks, masks, total, pos) = prepare_tasks(contigs);
        let (means, inv_stds) = compute_stats(contigs, extractor, &tasks, total);
        let degen = [0, 1].map(|h| total == 0 || pos[h] == 0 || pos[h] >= total);
        let mut w = init_weights(dim, total, pos);

        if total > 0 && (!degen[0] || !degen[1]) {
            let lens = [w.0.len(), w.1.len(), w.2.len(), w.3.len()];
            let mut adam = (
                lens.map(|n| vec![0.0; n]),
                lens.map(|n| vec![0.0; n]),
                0usize,
            );
            let mut seed = 42u64;
            let spe = total.div_ceil(BATCH).max(1);
            let epochs = EPOCHS.max(MIN_STEPS.div_ceil(spe));
            let total_steps = epochs * spe;
            let mut order: Vec<usize> = (0..tasks.len()).collect();
            for _ in 0..epochs {
                shuffle(&mut seed, &mut order);
                for grp in order.chunks(BLOCKS_PER_BUF) {
                    let (xb, yb) = extract_buffer(
                        contigs,
                        extractor,
                        &tasks,
                        grp,
                        &masks,
                        (&means, &inv_stds),
                    );
                    let mut perm: Vec<usize> = (0..yb.len()).collect();
                    shuffle(&mut seed, &mut perm);
                    for batch in perm.chunks(BATCH) {
                        step_minibatch(&mut w, &mut adam, (&xb, &yb), batch, total_steps);
                    }
                }
            }
        }
        for h in 0..2 {
            if degen[h] {
                for j in 0..HIDDEN {
                    w.2[(j, h)] = 0.0;
                }
                w.3[h] = if total > 0 && pos[h] >= total {
                    DEGEN_LOGIT
                } else {
                    -DEGEN_LOGIT
                };
            }
        }
        for i in 0..dim {
            for j in 0..HIDDEN {
                let v = w.0[(i, j)] * inv_stds[i];
                w.0[(i, j)] = v;
                w.1[j] -= v * means[i];
            }
        }
        let prov = build_model(extractor.config().clone(), w.clone(), [0.5, 0.5]).unwrap();
        let thresholds = find_thresholds(&prov, contigs, extractor, &tasks, &masks, degen);
        Box::new(build_model(extractor.config().clone(), w, thresholds).unwrap())
    }
}

fn save_model<W: Write + ?Sized>(m: &Model, w: &mut W, l: &str) -> Result<(), String> {
    let e = |err: std::io::Error| format!("{l}: {err}");
    let ju = |v: &[usize]| {
        v.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",")
    };
    let jf = |v: &[f64]| {
        v.iter()
            .map(|x| format!("{x:.17e}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    for line in [
        MAGIC.to_owned(),
        format!("scales={}", ju(&m.config.scales)),
        format!("cycles={}", ju(&m.config.cycles)),
        format!("hidden={}", m.b1.len()),
        format!("w1={}", jf(m.w1.as_slice().unwrap())),
        format!("b1={}", jf(m.b1.as_slice().unwrap())),
        format!("w2={}", jf(m.w2.as_slice().unwrap())),
        format!("b2={}", jf(m.b2.as_slice().unwrap())),
        format!("thresholds={}", jf(&m.thresholds)),
    ] {
        writeln!(w, "{line}").map_err(e)?;
    }
    Ok(())
}

fn load_model<R: BufRead + ?Sized>(r: &mut R, l: &str) -> Result<Model, String> {
    let mut lines = r.lines();
    if lines
        .next()
        .ok_or_else(|| format!("{l}: empty model file"))?
        .map_err(|e| format!("{l}: {e}"))?
        .trim()
        != MAGIC
    {
        return Err(format!("{l}: invalid model header"));
    }
    let mut kv = HashMap::new();
    for line in lines {
        let line = line.map_err(|e| format!("{l}: {e}"))?;
        if let Some((k, v)) = line.trim().split_once('=') {
            kv.insert(k.trim().to_owned(), v.trim().to_owned());
        }
    }
    let get = |k: &str| {
        kv.get(k)
            .map(String::as_str)
            .ok_or_else(|| format!("{l}: missing '{k}'"))
    };
    let pu = |s: &str| {
        s.trim()
            .parse::<usize>()
            .map_err(|_| format!("{l}: invalid int"))
    };
    let pf = |s: &str| {
        s.trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("{l}: invalid float"))
    };
    let cfg = WaveletConfig {
        scales: get("scales")?
            .split(',')
            .map(pu)
            .collect::<Result<_, _>>()?,
        cycles: get("cycles")?
            .split(',')
            .map(pu)
            .collect::<Result<_, _>>()?,
    };
    cfg.validate().map_err(|e| format!("{l}: {e}"))?;
    let dim = cfg.valid_pairs().len() * 2 * NUM_MAPPINGS;
    let h = pu(get("hidden")?)?;
    let w1 = Array2::from_shape_vec(
        (dim, h),
        get("w1")?.split(',').map(pf).collect::<Result<_, _>>()?,
    )
    .map_err(|_| format!("{l}: invalid w1"))?;
    let b1 = Array1::from_vec(get("b1")?.split(',').map(pf).collect::<Result<_, _>>()?);
    let w2 = Array2::from_shape_vec(
        (h, 2),
        get("w2")?.split(',').map(pf).collect::<Result<_, _>>()?,
    )
    .map_err(|_| format!("{l}: invalid w2"))?;
    let b2 = Array1::from_vec(get("b2")?.split(',').map(pf).collect::<Result<_, _>>()?);
    let th: [f64; 2] = get("thresholds")?
        .split(',')
        .map(pf)
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| format!("{l}: invalid thresholds"))?;
    build_model(cfg, (w1, b1, w2, b2), th).map_err(|e| format!("{l}: {e}"))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ModelStore;

impl crate::annotate::ModelStore for ModelStore {
    fn save(&self, model: &dyn SpliceModel, path: &Path) -> Result<(), String> {
        let m = (model as &dyn Any)
            .downcast_ref::<Model>()
            .ok_or_else(|| "unsupported model type for ModelStore".to_owned())?;
        with_writer(path, |w, l| save_model(m, w, l))
    }

    fn load(&self, path: &Path) -> Result<Box<dyn SpliceModel>, String> {
        Ok(Box::new(with_reader(path, |r, l| load_model(r, l))?))
    }
}
