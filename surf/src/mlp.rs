use std::any::Any;
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;

use ndarray::{Array1, Array2, ArrayView2, Axis};
use rayon::prelude::*;

use crate::annotate::{ModelStore, SpliceModel, SpliceTrainer, TrainingContig};
use crate::io::{TextReader, TextWriter};
use crate::mapping::ComplexMapping;
use crate::seq::{PackedSeq, Strand};
use crate::site::{PredictedSpliceSite, SpliceSiteKind, num_site_positions};
use crate::wavelet::{FeatureExtractor, WaveletConfig};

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
pub struct MlpModel {
    config: WaveletConfig,
    w1: Array2<f64>,
    b1: Array1<f64>,
    w2: Array2<f64>,
    b2: Array1<f64>,
    thresholds: [f64; 2],
    logit_thresholds: [f64; 2],
}

impl MlpModel {
    fn from_parts(
        config: WaveletConfig,
        w1: Array2<f64>,
        b1: Array1<f64>,
        w2: Array2<f64>,
        b2: Array1<f64>,
        thresholds: [f64; 2],
    ) -> Result<Self, String> {
        config.validate()?;
        let dim = config.valid_pairs().len() * 2 * ComplexMapping::ALL.len();
        let h = b1.len();
        if h == 0
            || w1.dim() != (dim, h)
            || w2.dim() != (h, 2)
            || b2.len() != 2
            || w1.iter().any(|v| !v.is_finite())
            || b1.iter().any(|v| !v.is_finite())
            || w2.iter().any(|v| !v.is_finite())
            || b2.iter().any(|v| !v.is_finite())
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
        Ok(Self {
            config,
            w1,
            b1,
            w2,
            b2,
            thresholds,
            logit_thresholds,
        })
    }

    fn forward_raw(&self, raw: &[f64], rows: usize) -> Array2<f64> {
        let x = ArrayView2::from_shape((rows, self.w1.nrows()), raw).unwrap();
        let mut h = x.dot(&self.w1);
        h += &self.b1;
        h.mapv_inplace(gelu);
        let mut logits = h.dot(&self.w2);
        logits += &self.b2;
        logits
    }
}

impl SpliceModel for MlpModel {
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
                    let logits = self.forward_raw(&raw[..len * dim], len);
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

#[derive(Clone, Copy, Debug, Default)]
pub struct MlpTrainer;

impl SpliceTrainer for MlpTrainer {
    fn train(
        &self,
        contigs: &[TrainingContig<'_>],
        extractor: &dyn FeatureExtractor,
    ) -> Box<dyn SpliceModel> {
        let dim = extractor.dim();
        let mut tasks = Vec::new();
        let mut masks = [Vec::new(), Vec::new()];
        let (mut total_sites, mut positives) = (0usize, [0usize; 2]);
        for (ci, contig) in contigs.iter().enumerate() {
            let n = num_site_positions(contig.seq.len());
            total_sites += n;
            for (h, pos_list) in [&contig.labels.donors, &contig.labels.acceptors]
                .into_iter()
                .enumerate()
            {
                let mut m = vec![false; n];
                for &p in pos_list {
                    if p < n && !m[p] {
                        m[p] = true;
                        positives[h] += 1;
                    }
                }
                masks[h].push(m);
            }
            for start in (0..n).step_by(CHUNK) {
                tasks.push((ci, start, (n - start).min(CHUNK)));
            }
        }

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
        let nf = total_sites.max(1) as f64;
        let means: Vec<f64> = s1.iter().map(|&v| v / nf).collect();
        let inv_stds: Vec<f64> = s2
            .iter()
            .zip(&means)
            .map(|(&q, &m)| {
                let sd = (q / nf - m * m).max(0.0).sqrt();
                if total_sites > 0 && sd > EPS {
                    1.0 / sd
                } else {
                    0.0
                }
            })
            .collect();

        let degen =
            [0, 1].map(|h| total_sites == 0 || positives[h] == 0 || positives[h] >= total_sites);
        let mut seed = 42u64;
        let mut w1 = Array2::from_shape_fn((dim, HIDDEN), |_| {
            rng_normal(&mut seed) * (2.0 / dim.max(1) as f64).sqrt()
        });
        let mut b1 = Array1::zeros(HIDDEN);
        let mut w2 = Array2::from_shape_fn((HIDDEN, 2), |_| {
            rng_normal(&mut seed) * (1.0 / HIDDEN as f64).sqrt()
        });
        let mut b2 = Array1::from_vec(
            [0, 1]
                .map(|h| {
                    if total_sites == 0 || positives[h] == 0 {
                        -DEGEN_LOGIT
                    } else if positives[h] >= total_sites {
                        DEGEN_LOGIT
                    } else {
                        let p = positives[h] as f64 / total_sites as f64;
                        (p / (1.0 - p)).ln().clamp(-DEGEN_LOGIT, DEGEN_LOGIT)
                    }
                })
                .to_vec(),
        );

        if total_sites > 0 && (!degen[0] || !degen[1]) {
            let lens = [w1.len(), b1.len(), w2.len(), b2.len()];
            let (mut m_st, mut v_st, mut step) = (
                lens.map(|n| vec![0.0; n]),
                lens.map(|n| vec![0.0; n]),
                0usize,
            );
            let mut shuf_seed = 42u64;
            let spe = total_sites.div_ceil(BATCH).max(1);
            let epochs = EPOCHS.max(MIN_STEPS.div_ceil(spe));
            let total_steps = epochs * spe;
            let mut order: Vec<usize> = (0..tasks.len()).collect();

            for _ in 0..epochs {
                shuffle(&mut shuf_seed, &mut order);
                for grp in order.chunks(BLOCKS_PER_BUF) {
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
                                        xf[r * dim + j] =
                                            ((raw[r * dim + j] - means[j]) * inv_stds[j]) as f32;
                                    }
                                }
                                let yf = (0..len)
                                    .map(|r| [masks[0][ci][start + r], masks[1][ci][start + r]])
                                    .collect();
                                (xf, yf)
                            },
                        )
                        .collect();
                    let n_buf: usize = blocks.iter().map(|b| b.1.len()).sum();
                    let (mut x_buf, mut y_buf) =
                        (Vec::with_capacity(n_buf * dim), Vec::with_capacity(n_buf));
                    for (xf, yf) in blocks {
                        x_buf.extend_from_slice(&xf);
                        y_buf.extend_from_slice(&yf);
                    }
                    let mut perm: Vec<usize> = (0..n_buf).collect();
                    shuffle(&mut shuf_seed, &mut perm);
                    for batch in perm.chunks(BATCH) {
                        let inv_bs = 1.0 / batch.len() as f64;
                        let (gw1, gb1, gw2, gb2) = batch
                            .par_chunks(GRAD_CHUNK)
                            .map(|sub| {
                                let z = Array2::from_shape_fn((sub.len(), dim), |(r, j)| {
                                    f64::from(x_buf[sub[r] * dim + j])
                                });
                                let mut pre = z.dot(&w1);
                                pre += &b1;
                                let act = pre.mapv(gelu);
                                let mut logits = act.dot(&w2);
                                logits += &b2;
                                let mut d_out = Array2::zeros((sub.len(), 2));
                                for (r, &idx) in sub.iter().enumerate() {
                                    for c in 0..2 {
                                        d_out[(r, c)] = (sigmoid(logits[(r, c)])
                                            - f64::from(u8::from(y_buf[idx][c])))
                                            * inv_bs;
                                    }
                                }
                                let dw2 = act.t().dot(&d_out);
                                let db2 = d_out.sum_axis(Axis(0));
                                let mut d_h = d_out.dot(&w2.t());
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
                        let prog = step as f64 / total_steps.max(1) as f64;
                        let lr = LR_MIN
                            + 0.5 * (LR_MAX - LR_MIN) * (1.0 + (std::f64::consts::PI * prog).cos());
                        step += 1;
                        let bc1 = 1.0 - 0.9_f64.powi(step as i32);
                        let bc2 = 1.0 - 0.999_f64.powi(step as i32);
                        let params: [&mut [f64]; 4] = [
                            w1.as_slice_mut().unwrap(),
                            b1.as_slice_mut().unwrap(),
                            w2.as_slice_mut().unwrap(),
                            b2.as_slice_mut().unwrap(),
                        ];
                        let grads = [
                            gw1.as_slice().unwrap(),
                            gb1.as_slice().unwrap(),
                            gw2.as_slice().unwrap(),
                            gb2.as_slice().unwrap(),
                        ];
                        for (k, (p, gk)) in params.into_iter().zip(grads).enumerate() {
                            let decay = if k % 2 == 0 { WD } else { 0.0 };
                            for i in 0..p.len() {
                                m_st[k][i] = 0.9 * m_st[k][i] + 0.1 * gk[i];
                                v_st[k][i] = 0.999 * v_st[k][i] + 0.001 * gk[i] * gk[i];
                                p[i] = p[i] * (1.0 - lr * decay)
                                    - lr * (m_st[k][i] / bc1) / ((v_st[k][i] / bc2).sqrt() + 1e-8);
                            }
                        }
                    }
                }
            }
        }
        for h in 0..2 {
            if degen[h] {
                for j in 0..HIDDEN {
                    w2[(j, h)] = 0.0;
                }
                b2[h] = if total_sites > 0 && positives[h] >= total_sites {
                    DEGEN_LOGIT
                } else {
                    -DEGEN_LOGIT
                };
            }
        }
        for i in 0..dim {
            for j in 0..HIDDEN {
                let w = w1[(i, j)] * inv_stds[i];
                w1[(i, j)] = w;
                b1[j] -= w * means[i];
            }
        }

        let prov = MlpModel::from_parts(
            extractor.config().clone(),
            w1.clone(),
            b1.clone(),
            w2.clone(),
            b2.clone(),
            [0.5, 0.5],
        )
        .unwrap();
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
                    let logits = prov.forward_raw(&raw[..len * dim], len);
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
        let thresholds = [0, 1].map(|h| {
            if degen[h] {
                0.5
            } else {
                f1_threshold(&mut cands[h])
            }
        });
        Box::new(
            MlpModel::from_parts(extractor.config().clone(), w1, b1, w2, b2, thresholds).unwrap(),
        )
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MlpModelStore;

impl MlpModelStore {
    fn save_to<W: Write + ?Sized>(&self, m: &MlpModel, w: &mut W, l: &str) -> Result<(), String> {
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

    fn load_from<R: BufRead + ?Sized>(&self, r: &mut R, l: &str) -> Result<MlpModel, String> {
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
        let scales: Vec<usize> = get("scales")?
            .split(',')
            .map(pu)
            .collect::<Result<_, _>>()?;
        let cycles: Vec<usize> = get("cycles")?
            .split(',')
            .map(pu)
            .collect::<Result<_, _>>()?;
        let cfg = WaveletConfig { scales, cycles };
        cfg.validate().map_err(|e| format!("{l}: {e}"))?;
        let dim = cfg.valid_pairs().len() * 2 * ComplexMapping::ALL.len();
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
        MlpModel::from_parts(cfg, w1, b1, w2, b2, th).map_err(|e| format!("{l}: {e}"))
    }
}

impl ModelStore for MlpModelStore {
    fn save(&self, model: &dyn SpliceModel, path: &Path) -> Result<(), String> {
        let m = (model as &dyn Any)
            .downcast_ref::<MlpModel>()
            .ok_or_else(|| "unsupported model type for MlpModelStore".to_owned())?;
        TextWriter::with_writer(path, |w, l| self.save_to(m, w, l))
    }

    fn load(&self, path: &Path) -> Result<Box<dyn SpliceModel>, String> {
        Ok(Box::new(TextReader::with_reader(path, |r, l| {
            self.load_from(r, l)
        })?))
    }
}
