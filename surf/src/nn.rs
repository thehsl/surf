use std::any::Any;
use std::io::BufRead;
use std::path::Path;

use ndarray::{Array1, Array2, ArrayView2, Axis, s};
use rayon::prelude::*;

use crate::annotate::{SpliceModel, SpliceTrainer, TrainingContig};
use crate::bed::{PredictedSpliceSite, SpliceSiteKind};
use crate::io::{with_reader, with_writer};
use crate::seq::{PackedSeq, Strand, num_site_positions};
use crate::wavelet::{FeatureExtractor, NUM_MAPPINGS, WaveletConfig};

const MAGIC: &str = "surf-cnn";
const H: usize = 32;
const K: usize = 9;
const R: isize = (K / 2) as isize;
const DIL: [isize; 4] = [1, 4, 16, 64];
const HALO: usize = 4 * (1 + 4 + 16 + 64);
const EPOCHS: usize = 12;
const MIN_STEPS: usize = 200;
const CHUNK: usize = 2048;
const BATCH_CHUNKS: usize = 64;
const LR_MAX: f64 = 3e-3;
const LR_MIN: f64 = 1e-4;
const WD: f64 = 1e-2;
const DEGEN: f64 = 30.0;
const GELU_C: f64 = 0.797_884_560_802_865_4;
const GELU_K: f64 = 0.044_715;

#[derive(Clone)]
struct Block {
    dw: Array2<f64>,
    pw: Array2<f64>,
    pb: Array1<f64>,
}

#[derive(Clone)]
struct Params {
    w1: Array2<f64>,
    b1: Array1<f64>,
    blks: [Block; 4],
    w2: Array2<f64>,
    b2: Array1<f64>,
}

impl Params {
    fn zeros(dim: usize) -> Self {
        Self {
            w1: Array2::zeros((dim, H)),
            b1: Array1::zeros(H),
            blks: std::array::from_fn(|_| Block {
                dw: Array2::zeros((K, H)),
                pw: Array2::zeros((H, H)),
                pb: Array1::zeros(H),
            }),
            w2: Array2::zeros((H, 2)),
            b2: Array1::zeros(2),
        }
    }

    fn views(&self) -> Vec<&[f64]> {
        let mut v = vec![self.w1.as_slice().unwrap(), self.b1.as_slice().unwrap()];
        for b in &self.blks {
            v.extend([
                b.dw.as_slice().unwrap(),
                b.pw.as_slice().unwrap(),
                b.pb.as_slice().unwrap(),
            ]);
        }
        v.extend([self.w2.as_slice().unwrap(), self.b2.as_slice().unwrap()]);
        v
    }

    fn views_mut(&mut self) -> Vec<(&mut [f64], bool)> {
        let mut v = vec![
            (self.w1.as_slice_mut().unwrap(), true),
            (self.b1.as_slice_mut().unwrap(), false),
        ];
        for b in &mut self.blks {
            v.push((b.dw.as_slice_mut().unwrap(), true));
            v.push((b.pw.as_slice_mut().unwrap(), true));
            v.push((b.pb.as_slice_mut().unwrap(), false));
        }
        v.push((self.w2.as_slice_mut().unwrap(), true));
        v.push((self.b2.as_slice_mut().unwrap(), false));
        v
    }
}

pub struct Model {
    config: WaveletConfig,
    p: Params,
    thresholds: [f64; 2],
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        x.exp() / (1.0 + x.exp())
    }
}

#[inline]
fn gelu(z: f64) -> f64 {
    0.5 * z * (1.0 + (GELU_C * (z + GELU_K * z * z * z)).tanh())
}

#[inline]
fn gelu_grad(z: f64) -> f64 {
    let t = (GELU_C * (z + GELU_K * z * z * z)).tanh();
    0.5 * (1.0 + t + z * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * GELU_K * z * z))
}

fn rng_u64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = ((*s ^ (*s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ ((*s ^ (*s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 27))
        .wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rng_normal(s: &mut u64) -> f64 {
    let u1 = (((rng_u64(s) >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)).max(1e-30);
    let u2 = ((rng_u64(s) >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn extract_oriented(
    seq: &PackedSeq,
    lo: usize,
    len: usize,
    strand: Strand,
    ext: &dyn FeatureExtractor,
    stats: Option<(&[f64], &[f64])>,
    buf: &mut Vec<f64>,
) -> Array2<f64> {
    let d = ext.dim();
    buf.resize(len * d, 0.0);
    ext.extract_chunk(seq, lo, len, strand, &mut buf[..len * d]);
    if let Some((means, inv_stds)) = stats {
        for row in buf[..len * d].chunks_exact_mut(d) {
            for j in 0..d {
                row[j] = (row[j] - means[j]) * inv_stds[j];
            }
        }
    }
    let mut x = ArrayView2::from_shape((len, d), &buf[..len * d])
        .unwrap()
        .to_owned();
    if strand == Strand::Minus {
        let sl = x.as_slice_mut().unwrap();
        for i in 0..(len / 2) {
            for c in 0..d {
                sl.swap(i * d + c, (len - 1 - i) * d + c);
            }
        }
    }
    x
}

fn apply_dw(h: &Array2<f64>, dw: &Array2<f64>, dil: isize) -> Array2<f64> {
    let t = h.nrows();
    let (hs, fs) = (h.as_slice().unwrap(), dw.as_slice().unwrap());
    let mut out = vec![0.0; t * H];
    for r in 0..t {
        let os = &mut out[r * H..(r + 1) * H];
        for m in 0..K {
            let src = r as isize + (m as isize - R) * dil;
            if src >= 0 && (src as usize) < t {
                let (ss, ws) = (
                    &hs[src as usize * H..(src as usize + 1) * H],
                    &fs[m * H..(m + 1) * H],
                );
                for c in 0..H {
                    os[c] += ss[c] * ws[c];
                }
            }
        }
    }
    Array2::from_shape_vec((t, H), out).unwrap()
}

fn forward_chunk(
    p: &Params,
    seq: &PackedSeq,
    start: usize,
    len: usize,
    strand: Strand,
    ext: &dyn FeatureExtractor,
    buf: &mut Vec<f64>,
) -> Array2<f64> {
    let n = num_site_positions(seq.len());
    let lo = start.saturating_sub(HALO);
    let elen = (start + len + HALO).min(n) - lo;
    let mut h =
        (extract_oriented(seq, lo, elen, strand, ext, None, buf).dot(&p.w1) + &p.b1).mapv(gelu);
    for (b, &dil) in p.blks.iter().zip(&DIL) {
        h += &(apply_dw(&h, &b.dw, dil).dot(&b.pw) + &b.pb).mapv(gelu);
    }
    let c0 = if strand == Strand::Plus {
        start - lo
    } else {
        elen - (start - lo + len)
    };
    h.slice(s![c0..c0 + len, ..]).dot(&p.w2) + &p.b2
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
        ext: &dyn FeatureExtractor,
    ) -> Vec<PredictedSpliceSite> {
        let n = num_site_positions(seq.len());
        let kinds = [SpliceSiteKind::Donor, SpliceSiteKind::Acceptor];
        (0..n.div_ceil(CHUNK))
            .into_par_iter()
            .map_init(Vec::<f64>::new, |buf, ci| {
                let (start, len) = (ci * CHUNK, (n - ci * CHUNK).min(CHUNK));
                let logits = forward_chunk(&self.p, seq, start, len, strand, ext, buf);
                let mut out = Vec::new();
                for r in 0..len {
                    let row = if strand == Strand::Plus {
                        r
                    } else {
                        len - 1 - r
                    };
                    for k in 0..2 {
                        let score = sigmoid(logits[(row, k)]);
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
                out
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            })
    }
}

fn chunk_grad(
    p: &Params,
    c: &TrainingContig<'_>,
    (ci, start, len): (usize, usize, usize),
    ext: &dyn FeatureExtractor,
    masks: &[Vec<Vec<bool>>; 2],
    (means, inv_stds, inv_bs): (&[f64], &[f64], f64),
    buf: &mut Vec<f64>,
) -> Params {
    let dim = p.w1.nrows();
    let n = num_site_positions(c.seq.len());
    let lo = start.saturating_sub(HALO);
    let elen = (start + len + HALO).min(n) - lo;
    let x = extract_oriented(c.seq, lo, elen, c.strand, ext, Some((means, inv_stds)), buf);

    let pre0 = x.dot(&p.w1) + &p.b1;
    let (mut hs, mut us, mut pres) = (
        vec![pre0.mapv(gelu)],
        Vec::with_capacity(4),
        Vec::with_capacity(4),
    );
    for (b, &dil) in p.blks.iter().zip(&DIL) {
        let u = apply_dw(hs.last().unwrap(), &b.dw, dil);
        let pre = u.dot(&b.pw) + &b.pb;
        hs.push(hs.last().unwrap() + &pre.mapv(gelu));
        us.push(u);
        pres.push(pre);
    }

    let c0 = if c.strand == Strand::Plus {
        start - lo
    } else {
        elen - (start - lo + len)
    };
    let h_core = hs[4].slice(s![c0..c0 + len, ..]);
    let logits = h_core.dot(&p.w2) + &p.b2;

    let mut d_out = Array2::zeros((len, 2));
    for r in 0..len {
        let row = if c.strand == Strand::Plus {
            r
        } else {
            len - 1 - r
        };
        for k in 0..2 {
            d_out[(row, k)] =
                (sigmoid(logits[(row, k)]) - f64::from(u8::from(masks[k][ci][start + r]))) * inv_bs;
        }
    }

    let mut g = Params::zeros(dim);
    g.w2 = h_core.t().dot(&d_out);
    g.b2 = d_out.sum_axis(Axis(0));
    let mut dh = Array2::zeros((elen, H));
    dh.slice_mut(s![c0..c0 + len, ..])
        .assign(&d_out.dot(&p.w2.t()));

    for bi in (0..4).rev() {
        let mut d_pre = dh.clone();
        d_pre.zip_mut_with(&pres[bi], |v, &z| *v *= gelu_grad(z));
        g.blks[bi].pw = us[bi].t().dot(&d_pre);
        g.blks[bi].pb = d_pre.sum_axis(Axis(0));
        let d_u = d_pre.dot(&p.blks[bi].pw.t());
        let (h_in, dus, fs) = (
            hs[bi].as_slice().unwrap(),
            d_u.as_slice().unwrap(),
            p.blks[bi].dw.as_slice().unwrap(),
        );
        let (ddw, dhs) = (
            g.blks[bi].dw.as_slice_mut().unwrap(),
            dh.as_slice_mut().unwrap(),
        );
        for r in 0..elen {
            for m in 0..K {
                let src = r as isize + (m as isize - R) * DIL[bi];
                if src >= 0 && (src as usize) < elen {
                    let (o, s, w) = (r * H, src as usize * H, m * H);
                    for ch in 0..H {
                        ddw[w + ch] += dus[o + ch] * h_in[s + ch];
                        dhs[s + ch] += dus[o + ch] * fs[w + ch];
                    }
                }
            }
        }
    }
    dh.zip_mut_with(&pre0, |v, &z| *v *= gelu_grad(z));
    g.w1 = x.t().dot(&dh);
    g.b1 = dh.sum_axis(Axis(0));
    g
}

fn f1_threshold(pairs: &mut [(f64, bool)], total_pos: usize) -> f64 {
    if total_pos == 0 || pairs.is_empty() {
        return 0.5;
    }
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let (mut tp, mut fp, mut best_f1, mut best_t, mut i) = (0usize, 0usize, 0.0, 0.5, 0);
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

#[derive(Clone, Copy, Debug, Default)]
pub struct Trainer;

impl SpliceTrainer for Trainer {
    fn train(
        &self,
        contigs: &[TrainingContig<'_>],
        ext: &dyn FeatureExtractor,
    ) -> Box<dyn SpliceModel> {
        let dim = ext.dim();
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
                for &idx in ps {
                    if idx < n && !std::mem::replace(&mut m[idx], true) {
                        pos[h] += 1;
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
                || (vec![0.0; CHUNK * dim], vec![0.0; dim], vec![0.0; dim]),
                |(mut raw, mut a1, mut a2), &(ci, start, len)| {
                    ext.extract_chunk(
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
                if total > 0 && sd > 1e-12 {
                    1.0 / sd
                } else {
                    0.0
                }
            })
            .collect();

        let degen = pos
            .map(|pk| total == 0 || pk == 0 || pk >= total || inv_stds.iter().all(|&v| v == 0.0));
        let mut seed = 42u64;
        let mut p = Params::zeros(dim);
        p.w1.mapv_inplace(|_| rng_normal(&mut seed) * (2.0 / dim.max(1) as f64).sqrt());
        for b in &mut p.blks {
            b.dw.mapv_inplace(|_| rng_normal(&mut seed) * (0.25 / K as f64).sqrt());
            b.dw.row_mut(R as usize).mapv_inplace(|v| v + 0.5);
            b.pw.mapv_inplace(|_| rng_normal(&mut seed) * (0.25 / H as f64).sqrt());
        }
        p.w2.mapv_inplace(|_| rng_normal(&mut seed) * (1.0 / H as f64).sqrt());
        for (k, &pk) in pos.iter().enumerate() {
            p.b2[k] = if total == 0 || pk == 0 {
                -DEGEN
            } else if pk >= total {
                DEGEN
            } else {
                let r = pk as f64 / total as f64;
                (r / (1.0 - r)).ln().clamp(-DEGEN, DEGEN)
            };
        }

        if total > 0 && (!degen[0] || !degen[1]) {
            let mut mom: Vec<_> = p
                .views()
                .into_iter()
                .map(|s| (vec![0.0; s.len()], vec![0.0; s.len()]))
                .collect();
            let spe = tasks.len().div_ceil(BATCH_CHUNKS).max(1);
            let epochs = EPOCHS.max(MIN_STEPS.div_ceil(spe));
            let (total_steps, ref_sites, mut step) =
                (epochs * spe, total.clamp(1, CHUNK * BATCH_CHUNKS), 0i32);
            let mut order: Vec<usize> = (0..tasks.len()).collect();
            for _ in 0..epochs {
                for i in (1..order.len()).rev() {
                    order.swap(i, (rng_u64(&mut seed) as usize) % (i + 1));
                }
                for grp in order.chunks(BATCH_CHUNKS) {
                    let bs: usize = grp.iter().map(|&ti| tasks[ti].2).sum();
                    let inv_bs = 1.0 / bs.max(1) as f64;
                    let grad = grp
                        .par_iter()
                        .map_init(Vec::<f64>::new, |buf, &ti| {
                            chunk_grad(
                                &p,
                                &contigs[tasks[ti].0],
                                tasks[ti],
                                ext,
                                &masks,
                                (&means, &inv_stds, inv_bs),
                                buf,
                            )
                        })
                        .reduce(
                            || Params::zeros(dim),
                            |mut a, b| {
                                for ((av, _), bv) in a.views_mut().into_iter().zip(b.views()) {
                                    for (x, &y) in av.iter_mut().zip(bv) {
                                        *x += y;
                                    }
                                }
                                a
                            },
                        );
                    let lr = (LR_MIN
                        + 0.5
                            * (LR_MAX - LR_MIN)
                            * (1.0
                                + (std::f64::consts::PI
                                    * (step as f64 / total_steps.max(1) as f64).min(1.0))
                                .cos()))
                        * (bs as f64 / ref_sites as f64);
                    step += 1;
                    let (bc1, bc2) = (1.0 - 0.9_f64.powi(step), 1.0 - 0.999_f64.powi(step));
                    for (((pv, wd), gv), (m1, m2)) in
                        p.views_mut().into_iter().zip(grad.views()).zip(&mut mom)
                    {
                        let decay = if wd { 1.0 - lr * WD } else { 1.0 };
                        for i in 0..pv.len() {
                            m1[i] = 0.9 * m1[i] + 0.1 * gv[i];
                            m2[i] = 0.999 * m2[i] + 0.001 * gv[i] * gv[i];
                            pv[i] =
                                pv[i] * decay - lr * (m1[i] / bc1) / ((m2[i] / bc2).sqrt() + 1e-8);
                        }
                    }
                }
            }
        }
        for k in 0..2 {
            if degen[k] {
                p.w2.column_mut(k).fill(0.0);
                p.b2[k] = if total > 0 && pos[k] >= total {
                    DEGEN
                } else {
                    -DEGEN
                };
            }
        }
        for i in 0..dim {
            for j in 0..H {
                p.w1[(i, j)] *= inv_stds[i];
                p.b1[j] -= p.w1[(i, j)] * means[i];
            }
        }
        let mut cands = tasks
            .par_iter()
            .fold(
                || (Vec::<f64>::new(), [Vec::new(), Vec::new()]),
                |(mut buf, mut acc), &(ci, start, len)| {
                    let c = &contigs[ci];
                    let logits = forward_chunk(&p, c.seq, start, len, c.strand, ext, &mut buf);
                    for r in 0..len {
                        let row = if c.strand == Strand::Plus {
                            r
                        } else {
                            len - 1 - r
                        };
                        for k in 0..2 {
                            if !degen[k] {
                                let prob = sigmoid(logits[(row, k)]);
                                if prob >= 0.01 {
                                    acc[k].push((prob, masks[k][ci][start + r]));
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
        let thresholds = [0, 1].map(|k| {
            if degen[k] {
                0.5
            } else {
                f1_threshold(&mut cands[k], pos[k])
            }
        });
        Box::new(Model {
            config: ext.config().clone(),
            p,
            thresholds,
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ModelStore;

impl crate::annotate::ModelStore for ModelStore {
    fn save(&self, model: &dyn SpliceModel, path: &Path) -> Result<(), String> {
        let m = (model as &dyn Any)
            .downcast_ref::<Model>()
            .ok_or("unsupported model")?;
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
        let flat: Vec<f64> = m.p.views().into_iter().flatten().copied().collect();
        with_writer(path, |w, l| {
            for s in [
                MAGIC.into(),
                ju(&m.config.scales),
                ju(&m.config.cycles),
                jf(&m.thresholds),
                jf(&flat),
            ] {
                writeln!(w, "{s}").map_err(|e| format!("{l}: {e}"))?;
            }
            Ok(())
        })
    }

    fn load(&self, path: &Path) -> Result<Box<dyn SpliceModel>, String> {
        with_reader(path, |r, l| {
            let mut lines = r.lines().map(|x| x.map_err(|e| format!("{l}: {e}")));
            let mut next = || lines.next().ok_or_else(|| format!("{l}: truncated"))?;
            if next()?.trim() != MAGIC {
                return Err(format!("{l}: invalid header"));
            }
            let pu = |s: &str| {
                s.trim()
                    .parse::<usize>()
                    .map_err(|_| format!("{l}: bad int"))
            };
            let pf = |s: &str| {
                s.trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| format!("{l}: bad float"))
            };
            let cfg = WaveletConfig {
                scales: next()?.split(',').map(pu).collect::<Result<_, _>>()?,
                cycles: next()?.split(',').map(pu).collect::<Result<_, _>>()?,
            };
            cfg.validate().map_err(|e| format!("{l}: {e}"))?;
            let th: [f64; 2] = next()?
                .split(',')
                .map(pf)
                .collect::<Result<Vec<_>, _>>()?
                .try_into()
                .map_err(|_| format!("{l}: bad thresholds"))?;
            let vals: Vec<f64> = next()?.split(',').map(pf).collect::<Result<_, _>>()?;
            let mut p = Params::zeros(cfg.valid_pairs().len() * 2 * NUM_MAPPINGS);
            let exp: usize = p.views().into_iter().map(<[f64]>::len).sum();
            if vals.len() != exp {
                return Err(format!("{l}: expected {exp} params"));
            }
            let mut off = 0;
            for (sl, _) in p.views_mut() {
                sl.copy_from_slice(&vals[off..off + sl.len()]);
                off += sl.len();
            }
            Ok(Box::new(Model {
                config: cfg,
                p,
                thresholds: th,
            }) as Box<dyn SpliceModel>)
        })
    }
}
