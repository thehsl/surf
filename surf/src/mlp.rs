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

const MAGIC: &str = "surf-fir-v1";
const HIDDEN: usize = 16;
const FIR_RADIUS: usize = 32;
const FIR_LEN: usize = 2 * FIR_RADIUS + 1;
const EPOCHS: usize = 12;
const MIN_STEPS: usize = 200;
const CHUNK: usize = 2048;
const CHUNKS_PER_BATCH: usize = 64;
const LR_MAX: f64 = 3e-3;
const LR_MIN: f64 = 1e-4;
const WD: f64 = 1e-2;
const DEGEN_LOGIT: f64 = 30.0;
const EPS: f64 = 1e-12;
const GELU_C: f64 = 0.797_884_560_802_865_4;
const GELU_K: f64 = 0.044_715;

type Task = (usize, usize, usize);
type Masks = [Vec<Vec<bool>>; 2];

#[derive(Clone, Debug, PartialEq)]
struct Params {
    w1: Array2<f64>,
    b1: Array1<f64>,
    fir: Array2<f64>,
    w2: Array2<f64>,
    b2: Array1<f64>,
}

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

fn f1_threshold(pairs: &mut [(f64, bool)], total_pos: usize) -> f64 {
    if total_pos == 0 || pairs.is_empty() {
        return 0.5;
    }
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let (mut tp, mut fp, mut best_f1, mut best_t, mut i) = (0usize, 0usize, 0.0f64, 0.5, 0);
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
        if tp > 0 && f1 > best_f1 {
            (best_f1, best_t) = (f1, v);
        }
    }
    best_t
}

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    config: WaveletConfig,
    p: Params,
    thresholds: [f64; 2],
    logit_thresholds: [f64; 2],
}

fn build_model(config: WaveletConfig, p: Params, thresholds: [f64; 2]) -> Result<Model, String> {
    config.validate()?;
    let dim = config.valid_pairs().len() * 2 * NUM_MAPPINGS;
    let h = p.b1.len();
    let klen = p.fir.ncols();
    if h == 0
        || klen == 0
        || klen.is_multiple_of(2)
        || p.w1.dim() != (dim, h)
        || p.fir.nrows() != h
        || p.w2.dim() != (h, 2)
        || p.b2.len() != 2
        || p.w1
            .iter()
            .chain(&p.b1)
            .chain(&p.fir)
            .chain(&p.w2)
            .chain(&p.b2)
            .chain(&thresholds)
            .any(|v| !v.is_finite())
    {
        return Err("invalid FIR model parameters".into());
    }
    let logit_thresholds = thresholds.map(|t| {
        if t <= 0.0 {
            f64::NEG_INFINITY
        } else if t >= 1.0 {
            36.0
        } else {
            (t / (1.0 - t)).ln()
        }
    });
    Ok(Model {
        config,
        p,
        thresholds,
        logit_thresholds,
    })
}

fn extract_oriented(
    seq: &PackedSeq,
    ext_lo: usize,
    ext_len: usize,
    strand: Strand,
    extractor: &dyn FeatureExtractor,
    stats: Option<(&[f64], &[f64])>,
    buf: &mut Vec<f64>,
) -> Array2<f64> {
    let dim = extractor.dim();
    buf.resize(ext_len * dim, 0.0);
    extractor.extract_chunk(seq, ext_lo, ext_len, strand, &mut buf[..ext_len * dim]);
    if let Some((means, inv_stds)) = stats {
        for row in buf[..ext_len * dim].chunks_exact_mut(dim) {
            for j in 0..dim {
                row[j] = (row[j] - means[j]) * inv_stds[j];
            }
        }
    }
    let mut x = ArrayView2::from_shape((ext_len, dim), &buf[..ext_len * dim])
        .unwrap()
        .to_owned();
    if strand == Strand::Minus {
        let sl = x.as_slice_mut().unwrap();
        for i in 0..(ext_len / 2) {
            let (a, b) = (i * dim, (ext_len - 1 - i) * dim);
            for c in 0..dim {
                sl.swap(a + c, b + c);
            }
        }
    }
    x
}

fn core_offset(ext_lo: usize, ext_len: usize, start: usize, len: usize, strand: Strand) -> usize {
    match strand {
        Strand::Plus => start - ext_lo,
        Strand::Minus => ext_len - (start - ext_lo + len),
    }
}

fn apply_fir(h: &Array2<f64>, fir: &Array2<f64>, c0: usize, len: usize) -> Array2<f64> {
    let (t, ch) = h.dim();
    let klen = fir.ncols();
    let rad = (klen / 2) as isize;
    let (hs, fs) = (h.as_slice().unwrap(), fir.as_slice().unwrap());
    let mut out = vec![0.0f64; len * ch];
    for r in 0..len {
        let ti = (c0 + r) as isize;
        let o = r * ch;
        for m in 0..klen {
            let src = ti + m as isize - rad;
            if src >= 0 && (src as usize) < t {
                let s = (src as usize) * ch;
                for c in 0..ch {
                    out[o + c] += hs[s + c] * fs[c * klen + m];
                }
            }
        }
    }
    Array2::from_shape_vec((len, ch), out).unwrap()
}

fn forward_chunk(
    p: &Params,
    seq: &PackedSeq,
    start: usize,
    len: usize,
    strand: Strand,
    extractor: &dyn FeatureExtractor,
    buf: &mut Vec<f64>,
) -> Array2<f64> {
    let n_sites = num_site_positions(seq.len());
    let halo = p.fir.ncols() / 2;
    let ext_lo = start.saturating_sub(halo);
    let ext_len = (start + len + halo).min(n_sites) - ext_lo;
    let x = extract_oriented(seq, ext_lo, ext_len, strand, extractor, None, buf);
    let mut h = x.dot(&p.w1) + &p.b1;
    h.mapv_inplace(gelu);
    let c0 = core_offset(ext_lo, ext_len, start, len, strand);
    apply_fir(&h, &p.fir, c0, len).dot(&p.w2) + &p.b2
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
        let kinds = [SpliceSiteKind::Donor, SpliceSiteKind::Acceptor];
        (0..n_sites.div_ceil(CHUNK))
            .into_par_iter()
            .map_init(Vec::<f64>::new, |buf, ci| {
                let start = ci * CHUNK;
                let len = (n_sites - start).min(CHUNK);
                let logits = forward_chunk(&self.p, seq, start, len, strand, extractor, buf);
                let mut out = Vec::new();
                for r in 0..len {
                    let row = if strand == Strand::Plus {
                        r
                    } else {
                        len - 1 - r
                    };
                    for k in 0..2 {
                        let eta = logits[(row, k)];
                        if eta >= self.logit_thresholds[k] - 1e-6 {
                            let score = sigmoid(eta);
                            if score >= self.thresholds[k] {
                                out.push(PredictedSpliceSite {
                                    seqid: seqid.to_owned(),
                                    pos: start + r,
                                    strand,
                                    kind: kinds[k],
                                    score,
                                });
                            }
                        }
                    }
                }
                out
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            })
    }
}

fn prepare_tasks(contigs: &[TrainingContig<'_>]) -> (Vec<Task>, Masks, usize, [usize; 2]) {
    let (mut tasks, mut masks, mut total, mut pos) =
        (Vec::new(), [Vec::new(), Vec::new()], 0, [0; 2]);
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

fn init_params(dim: usize, total: usize, pos: [usize; 2]) -> Params {
    let mut seed = 42u64;
    let w1 = Array2::from_shape_fn((dim, HIDDEN), |_| {
        rng_normal(&mut seed) * (2.0 / dim.max(1) as f64).sqrt()
    });
    let mut fir = Array2::zeros((HIDDEN, FIR_LEN));
    for c in 0..HIDDEN {
        fir[(c, FIR_RADIUS)] = 1.0;
    }
    let w2 = Array2::from_shape_fn((HIDDEN, 2), |_| {
        rng_normal(&mut seed) * (1.0 / HIDDEN as f64).sqrt()
    });
    let b2 = Array1::from_vec(
        pos.map(|p| {
            if total == 0 || p == 0 {
                -DEGEN_LOGIT
            } else if p >= total {
                DEGEN_LOGIT
            } else {
                let r = p as f64 / total as f64;
                (r / (1.0 - r)).ln().clamp(-DEGEN_LOGIT, DEGEN_LOGIT)
            }
        })
        .to_vec(),
    );
    Params {
        w1,
        b1: Array1::zeros(HIDDEN),
        fir,
        w2,
        b2,
    }
}

fn zero_params(dim: usize) -> Params {
    Params {
        w1: Array2::zeros((dim, HIDDEN)),
        b1: Array1::zeros(HIDDEN),
        fir: Array2::zeros((HIDDEN, FIR_LEN)),
        w2: Array2::zeros((HIDDEN, 2)),
        b2: Array1::zeros(2),
    }
}

fn chunk_grad(
    p: &Params,
    c: &TrainingContig<'_>,
    task: Task,
    extractor: &dyn FeatureExtractor,
    masks: &Masks,
    norm: (&[f64], &[f64], f64),
    buf: &mut Vec<f64>,
) -> Params {
    let ((ci, start, len), (means, inv_stds, inv_bs)) = (task, norm);
    let n_sites = num_site_positions(c.seq.len());
    let ext_lo = start.saturating_sub(FIR_RADIUS);
    let ext_len = (start + len + FIR_RADIUS).min(n_sites) - ext_lo;
    let x = extract_oriented(
        c.seq,
        ext_lo,
        ext_len,
        c.strand,
        extractor,
        Some((means, inv_stds)),
        buf,
    );

    let pre = x.dot(&p.w1) + &p.b1;
    let h = pre.mapv(gelu);
    let c0 = core_offset(ext_lo, ext_len, start, len, c.strand);
    let f = apply_fir(&h, &p.fir, c0, len);
    let logits = f.dot(&p.w2) + &p.b2;

    let mut d_out = Array2::zeros((len, 2));
    for r in 0..len {
        let row = if c.strand == Strand::Plus {
            r
        } else {
            len - 1 - r
        };
        for k in 0..2 {
            let y = f64::from(u8::from(masks[k][ci][start + r]));
            d_out[(row, k)] = (sigmoid(logits[(row, k)]) - y) * inv_bs;
        }
    }

    let dw2 = f.t().dot(&d_out);
    let db2 = d_out.sum_axis(Axis(0));
    let df = d_out.dot(&p.w2.t());

    let (hs, dfs, fs) = (
        h.as_slice().unwrap(),
        df.as_slice().unwrap(),
        p.fir.as_slice().unwrap(),
    );
    let mut dfir = vec![0.0f64; HIDDEN * FIR_LEN];
    let mut dh = vec![0.0f64; ext_len * HIDDEN];
    let rad = FIR_RADIUS as isize;
    for r in 0..len {
        let ti = (c0 + r) as isize;
        let df_off = r * HIDDEN;
        for m in 0..FIR_LEN {
            let src = ti + m as isize - rad;
            if src >= 0 && (src as usize) < ext_len {
                let s_off = (src as usize) * HIDDEN;
                for ch in 0..HIDDEN {
                    let g = dfs[df_off + ch];
                    dfir[ch * FIR_LEN + m] += g * hs[s_off + ch];
                    dh[s_off + ch] += g * fs[ch * FIR_LEN + m];
                }
            }
        }
    }
    let mut dh_arr = Array2::from_shape_vec((ext_len, HIDDEN), dh).unwrap();
    dh_arr.zip_mut_with(&pre, |v, &z| *v *= gelu_grad(z));
    Params {
        w1: x.t().dot(&dh_arr),
        b1: dh_arr.sum_axis(Axis(0)),
        fir: Array2::from_shape_vec((HIDDEN, FIR_LEN), dfir).unwrap(),
        w2: dw2,
        b2: db2,
    }
}

fn find_thresholds(
    prov: &Model,
    contigs: &[TrainingContig<'_>],
    extractor: &dyn FeatureExtractor,
    tasks: &[Task],
    masks: &Masks,
    pos: [usize; 2],
    degen: [bool; 2],
) -> [f64; 2] {
    let mut cands = tasks
        .par_iter()
        .fold(
            || (Vec::<f64>::new(), [Vec::new(), Vec::new()]),
            |(mut buf, mut acc), &(ci, start, len)| {
                let c = &contigs[ci];
                let logits =
                    forward_chunk(&prov.p, c.seq, start, len, c.strand, extractor, &mut buf);
                for r in 0..len {
                    let row = if c.strand == Strand::Plus {
                        r
                    } else {
                        len - 1 - r
                    };
                    for k in 0..2 {
                        if !degen[k] {
                            let p = sigmoid(logits[(row, k)]);
                            if p >= 0.01 {
                                acc[k].push((p, masks[k][ci][start + r]));
                            }
                        }
                    }
                }
                (buf, acc)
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
            f1_threshold(&mut cands[h], pos[h])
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
        let degen = pos.map(|p| total == 0 || p == 0 || p >= total);
        let mut p = init_params(dim, total, pos);

        if total > 0 && (!degen[0] || !degen[1]) {
            let lens = [p.w1.len(), p.b1.len(), p.fir.len(), p.w2.len(), p.b2.len()];
            let (mut m1, mut m2, mut step, mut seed) = (
                lens.map(|n| vec![0.0; n]),
                lens.map(|n| vec![0.0; n]),
                0,
                42u64,
            );
            let spe = tasks.len().div_ceil(CHUNKS_PER_BATCH).max(1);
            let epochs = EPOCHS.max(MIN_STEPS.div_ceil(spe));
            let (total_steps, ref_sites) = (epochs * spe, total.clamp(1, CHUNK * CHUNKS_PER_BATCH));
            let mut order: Vec<usize> = (0..tasks.len()).collect();
            for _ in 0..epochs {
                shuffle(&mut seed, &mut order);
                for grp in order.chunks(CHUNKS_PER_BATCH) {
                    let bs: usize = grp.iter().map(|&ti| tasks[ti].2).sum();
                    let inv_bs = 1.0 / bs.max(1) as f64;
                    let grad = grp
                        .par_iter()
                        .map_init(Vec::<f64>::new, |buf, &ti| {
                            let task = tasks[ti];
                            chunk_grad(
                                &p,
                                &contigs[task.0],
                                task,
                                extractor,
                                &masks,
                                (&means, &inv_stds, inv_bs),
                                buf,
                            )
                        })
                        .reduce(
                            || zero_params(dim),
                            |mut a, b| {
                                a.w1 += &b.w1;
                                a.b1 += &b.b1;
                                a.fir += &b.fir;
                                a.w2 += &b.w2;
                                a.b2 += &b.b2;
                                a
                            },
                        );
                    let progress = (step as f64 / total_steps.max(1) as f64).min(1.0);
                    let lr = (LR_MIN
                        + 0.5
                            * (LR_MAX - LR_MIN)
                            * (1.0 + (std::f64::consts::PI * progress).cos()))
                        * (bs as f64 / ref_sites as f64);
                    step += 1;
                    let (bc1, bc2) = (1.0 - 0.9_f64.powi(step), 1.0 - 0.999_f64.powi(step));
                    let ps = [
                        (p.w1.as_slice_mut().unwrap(), WD),
                        (p.b1.as_slice_mut().unwrap(), 0.0),
                        (p.fir.as_slice_mut().unwrap(), WD),
                        (p.w2.as_slice_mut().unwrap(), WD),
                        (p.b2.as_slice_mut().unwrap(), 0.0),
                    ];
                    let gs = [
                        grad.w1.as_slice().unwrap(),
                        grad.b1.as_slice().unwrap(),
                        grad.fir.as_slice().unwrap(),
                        grad.w2.as_slice().unwrap(),
                        grad.b2.as_slice().unwrap(),
                    ];
                    for (k, ((pv, wd), gv)) in ps.into_iter().zip(gs).enumerate() {
                        for i in 0..pv.len() {
                            m1[k][i] = 0.9 * m1[k][i] + 0.1 * gv[i];
                            m2[k][i] = 0.999 * m2[k][i] + 0.001 * gv[i] * gv[i];
                            pv[i] = pv[i] * (1.0 - lr * wd)
                                - lr * (m1[k][i] / bc1) / ((m2[k][i] / bc2).sqrt() + 1e-8);
                        }
                    }
                }
            }
        }
        for h in 0..2 {
            if degen[h] {
                p.w2.column_mut(h).fill(0.0);
                p.b2[h] = if total > 0 && pos[h] >= total {
                    DEGEN_LOGIT
                } else {
                    -DEGEN_LOGIT
                };
            }
        }
        for i in 0..dim {
            for j in 0..HIDDEN {
                let v = p.w1[(i, j)] * inv_stds[i];
                p.w1[(i, j)] = v;
                p.b1[j] -= v * means[i];
            }
        }
        let prov = build_model(extractor.config().clone(), p.clone(), [0.5, 0.5]).unwrap();
        let thresholds = find_thresholds(&prov, contigs, extractor, &tasks, &masks, pos, degen);
        Box::new(build_model(extractor.config().clone(), p, thresholds).unwrap())
    }
}

fn save_model<W: Write + ?Sized>(m: &Model, w: &mut W, l: &str) -> Result<(), String> {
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
        format!("hidden={}", m.p.b1.len()),
        format!("fir_len={}", m.p.fir.ncols()),
        format!("w1={}", jf(m.p.w1.as_slice().unwrap())),
        format!("b1={}", jf(m.p.b1.as_slice().unwrap())),
        format!("fir={}", jf(m.p.fir.as_slice().unwrap())),
        format!("w2={}", jf(m.p.w2.as_slice().unwrap())),
        format!("b2={}", jf(m.p.b2.as_slice().unwrap())),
        format!("thresholds={}", jf(&m.thresholds)),
    ] {
        writeln!(w, "{line}").map_err(|err| format!("{l}: {err}"))?;
    }
    Ok(())
}

fn parse_csv<T>(raw: &str, f: impl Fn(&str) -> Result<T, String>) -> Result<Vec<T>, String> {
    raw.split(',').map(f).collect()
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
        scales: parse_csv(get("scales")?, pu)?,
        cycles: parse_csv(get("cycles")?, pu)?,
    };
    cfg.validate().map_err(|e| format!("{l}: {e}"))?;
    let (dim, h, klen) = (
        cfg.valid_pairs().len() * 2 * NUM_MAPPINGS,
        pu(get("hidden")?)?,
        pu(get("fir_len")?)?,
    );
    let w1 = Array2::from_shape_vec((dim, h), parse_csv(get("w1")?, pf)?)
        .map_err(|_| format!("{l}: invalid w1"))?;
    let b1 = Array1::from_vec(parse_csv(get("b1")?, pf)?);
    let fir = Array2::from_shape_vec((h, klen), parse_csv(get("fir")?, pf)?)
        .map_err(|_| format!("{l}: invalid fir"))?;
    let w2 = Array2::from_shape_vec((h, 2), parse_csv(get("w2")?, pf)?)
        .map_err(|_| format!("{l}: invalid w2"))?;
    let b2 = Array1::from_vec(parse_csv(get("b2")?, pf)?);
    let th: [f64; 2] = parse_csv(get("thresholds")?, pf)?
        .try_into()
        .map_err(|_| format!("{l}: invalid thresholds"))?;
    build_model(
        cfg,
        Params {
            w1,
            b1,
            fir,
            w2,
            b2,
        },
        th,
    )
    .map_err(|e| format!("{l}: {e}"))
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
