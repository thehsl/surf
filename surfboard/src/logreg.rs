use rayon::prelude::*;

use crate::haar::{HaarIndex, SITE_FEAT_DIM};

#[inline]
fn sigmoid(eta: f64) -> f64 {
    if eta >= 0.0 {
        1.0 / (1.0 + (-eta).exp())
    } else {
        let e = eta.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn softplus(eta: f64) -> f64 {
    if eta > 0.0 {
        eta + (-eta).exp().ln_1p()
    } else {
        eta.exp().ln_1p()
    }
}

fn cholesky_solve(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if s <= 0.0 || !s.is_finite() {
                    return None;
                }
                l[i * n + j] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i {
            s -= l[i * n + j] * y[j];
        }
        y[i] = s / l[i * n + i];
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for j in (i + 1)..n {
            s -= l[j * n + i] * x[j];
        }
        x[i] = s / l[i * n + i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

fn solve_newton_step(hess_upper: &[f64], grad: &[f64], p: usize) -> Vec<f64> {
    let mut sym = vec![0.0f64; p * p];
    for i in 0..p {
        for j in i..p {
            let v = hess_upper[i * p + j];
            sym[i * p + j] = v;
            sym[j * p + i] = v;
        }
    }
    let rhs: Vec<f64> = grad.iter().map(|&g| -g).collect();
    if let Some(step) = cholesky_solve(&sym, &rhs, p) {
        return step;
    }
    for &ridge in &[1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0] {
        let mut reg = sym.clone();
        for i in 0..p {
            reg[i * p + i] += ridge;
        }
        if let Some(step) = cholesky_solve(&reg, &rhs, p) {
            return step;
        }
    }
    rhs
}

pub trait RowSource: Sync {
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    fn for_each_row<F: FnMut(usize, &[f64])>(&self, start: usize, end: usize, f: F);
}

pub struct SiteFeatures<'a> {
    pub segments: &'a [(&'a [u8], &'a HaarIndex, &'a [i64], usize)],
    pub n_samples: usize,
}

impl RowSource for SiteFeatures<'_> {
    fn nrows(&self) -> usize {
        self.n_samples
    }
    fn ncols(&self) -> usize {
        SITE_FEAT_DIM
    }
    fn for_each_row<F: FnMut(usize, &[f64])>(&self, start: usize, end: usize, mut f: F) {
        let mut feat = [0.0f64; SITE_FEAT_DIM];
        let mut row = start;
        let mut seg = self
            .segments
            .partition_point(|&(_, _, pos, off)| off + pos.len() <= row);
        while row < end {
            let (tx, idx, pos, off) = self.segments[seg];
            let take_end = end.min(off + pos.len());
            for r in row..take_end {
                idx.eval_site_features(tx, pos[r - off], &mut feat);
                f(r, &feat);
            }
            row = take_end;
            seg += 1;
        }
    }
}

pub struct DenseRows<'a> {
    pub data: &'a [f64],
    pub n_samples: usize,
    pub d: usize,
}

impl RowSource for DenseRows<'_> {
    fn nrows(&self) -> usize {
        self.n_samples
    }
    fn ncols(&self) -> usize {
        self.d
    }
    fn for_each_row<F: FnMut(usize, &[f64])>(&self, start: usize, end: usize, mut f: F) {
        for r in start..end {
            f(r, &self.data[r * self.d..(r + 1) * self.d]);
        }
    }
}

#[derive(Clone, Debug)]
pub struct LinearModel {
    pub w_eff: Vec<f64>,
    pub b_eff: f64,
}

impl LinearModel {
    #[inline]
    pub fn score(&self, x: &[f64]) -> f64 {
        let mut eta = self.b_eff;
        for (&w, &v) in self.w_eff.iter().zip(x.iter()) {
            eta += w * v;
        }
        eta
    }
}

fn compute_mean_inv_std<M: RowSource>(mat: &M) -> (Vec<f64>, Vec<f64>) {
    let (n_samples, d) = (mat.nrows(), mat.ncols());
    let blk = 4096usize;
    let (total_n, mu, m2) = (0..n_samples.div_ceil(blk))
        .into_par_iter()
        .fold(
            || (0usize, vec![0.0; d], vec![0.0; d]),
            |(mut cnt, mut mean, mut m2), b| {
                mat.for_each_row(b * blk, ((b + 1) * blk).min(n_samples), |_, feat| {
                    cnt += 1;
                    let inv_c = 1.0 / cnt as f64;
                    for j in 0..d {
                        let delta = feat[j] - mean[j];
                        mean[j] += delta * inv_c;
                        m2[j] += delta * (feat[j] - mean[j]);
                    }
                });
                (cnt, mean, m2)
            },
        )
        .reduce(
            || (0usize, vec![0.0; d], vec![0.0; d]),
            |(na, mut ma, mut m2a), (nb, mb, m2b)| {
                if na == 0 {
                    return (nb, mb, m2b);
                }
                if nb == 0 {
                    return (na, ma, m2a);
                }
                let n = (na + nb) as f64;
                let (r, fac) = (nb as f64 / n, (na as f64 * nb as f64) / n);
                for j in 0..d {
                    let delta = mb[j] - ma[j];
                    ma[j] += delta * r;
                    m2a[j] += m2b[j] + delta * delta * fac;
                }
                (na + nb, ma, m2a)
            },
        );
    let inv_n = 1.0 / total_n.max(1) as f64;
    let inv_sd = m2
        .iter()
        .map(|&s| {
            let sd = (s * inv_n).sqrt();
            if sd == 0.0 { 1.0 } else { 1.0 / sd }
        })
        .collect();
    (mu, inv_sd)
}

pub fn fit_logreg<M: RowSource>(
    mat: &M,
    y: &[bool],
    l2_reg: f64,
) -> Option<(LinearModel, Vec<f64>)> {
    let (n_samples, d) = (mat.nrows(), mat.ncols());
    if n_samples < 4 || d == 0 || y.len() != n_samples {
        return None;
    }
    let n_pos = y.iter().filter(|&&v| v).count();
    let n_neg = n_samples - n_pos;
    if n_pos < 2 || n_neg < 2 {
        return None;
    }

    let (mu, inv_sd) = compute_mean_inv_std(mat);
    let p = d + 1;
    let mut theta = vec![0.0f64; p];
    theta[d] = (n_pos as f64 / n_neg as f64).ln();
    let inv_n = 1.0 / n_samples as f64;
    let mut post = vec![0.0f64; n_samples];
    const B: usize = 64;
    let blk = 4096usize;

    let flush_tile = |zw: &[f64], cnt: usize, hess: &mut [f64]| {
        let n4 = (p / 4) * 4;
        for jb in (0..n4).step_by(4) {
            let r: [&[f64]; 4] = std::array::from_fn(|u| &zw[(jb + u) * B..(jb + u) * B + cnt]);
            for kb in (jb..n4).step_by(4) {
                let c: [&[f64]; 4] = std::array::from_fn(|v| &zw[(kb + v) * B..(kb + v) * B + cnt]);
                let mut a = [[0.0f64; 4]; 4];
                for t in 0..cnt {
                    let (x0, x1, x2, x3) = (r[0][t], r[1][t], r[2][t], r[3][t]);
                    let (y0, y1, y2, y3) = (c[0][t], c[1][t], c[2][t], c[3][t]);
                    a[0] = [
                        a[0][0] + x0 * y0,
                        a[0][1] + x0 * y1,
                        a[0][2] + x0 * y2,
                        a[0][3] + x0 * y3,
                    ];
                    a[1] = [
                        a[1][0] + x1 * y0,
                        a[1][1] + x1 * y1,
                        a[1][2] + x1 * y2,
                        a[1][3] + x1 * y3,
                    ];
                    a[2] = [
                        a[2][0] + x2 * y0,
                        a[2][1] + x2 * y1,
                        a[2][2] + x2 * y2,
                        a[2][3] + x2 * y3,
                    ];
                    a[3] = [
                        a[3][0] + x3 * y0,
                        a[3][1] + x3 * y1,
                        a[3][2] + x3 * y2,
                        a[3][3] + x3 * y3,
                    ];
                }
                for u in 0..4 {
                    for v in 0..4 {
                        if jb + u <= kb + v {
                            hess[(jb + u) * p + kb + v] += a[u][v];
                        }
                    }
                }
            }
            for j in jb..jb + 4 {
                let rj = &zw[j * B..j * B + cnt];
                for k in n4.max(j)..p {
                    hess[j * p + k] += rj
                        .iter()
                        .zip(&zw[k * B..k * B + cnt])
                        .map(|(x, y)| x * y)
                        .sum::<f64>();
                }
            }
        }
        for j in n4..p {
            let rj = &zw[j * B..j * B + cnt];
            for k in j..p {
                hess[j * p + k] += rj
                    .iter()
                    .zip(&zw[k * B..k * B + cnt])
                    .map(|(x, y)| x * y)
                    .sum::<f64>();
            }
        }
    };

    let eval_gh = |th: &[f64], out: &mut [f64]| -> (f64, Vec<f64>, Vec<f64>) {
        let (w, b) = (&th[..d], th[d]);
        let (mut loss, mut grad, mut hess) = out
            .par_chunks_mut(blk)
            .enumerate()
            .fold(
                || {
                    (
                        0.0,
                        vec![0.0; p],
                        vec![0.0; p * p],
                        vec![0.0; p * B],
                        vec![0.0; d],
                    )
                },
                |(mut ll, mut lg, mut lh, mut zw, mut z), (bi, chunk)| {
                    let start = bi * blk;
                    let mut tc = 0usize;
                    mat.for_each_row(start, start + chunk.len(), |r, feat| {
                        let mut eta = b;
                        for j in 0..d {
                            let zj = (feat[j] - mu[j]) * inv_sd[j];
                            z[j] = zj;
                            eta += w[j] * zj;
                        }
                        chunk[r - start] = eta;
                        let yi = y[r];
                        ll += softplus(eta) - if yi { eta } else { 0.0 };
                        let prob = sigmoid(eta);
                        let resid = prob - if yi { 1.0 } else { 0.0 };
                        for j in 0..d {
                            lg[j] += resid * z[j];
                        }
                        lg[d] += resid;
                        let wt = prob * (1.0 - prob);
                        if wt > 1e-24 {
                            let sw = wt.sqrt();
                            for j in 0..d {
                                zw[j * B + tc] = sw * z[j];
                            }
                            zw[d * B + tc] = sw;
                            tc += 1;
                            if tc == B {
                                flush_tile(&zw, B, &mut lh);
                                tc = 0;
                            }
                        }
                    });
                    if tc > 0 {
                        flush_tile(&zw, tc, &mut lh);
                    }
                    (ll, lg, lh, zw, z)
                },
            )
            .map(|(l, g, h, _, _)| (l, g, h))
            .reduce(
                || (0.0, vec![0.0; p], vec![0.0; p * p]),
                |(l1, mut g1, mut h1), (l2, g2, h2)| {
                    for i in 0..p {
                        g1[i] += g2[i];
                        for j in i..p {
                            h1[i * p + j] += h2[i * p + j];
                        }
                    }
                    (l1 + l2, g1, h1)
                },
            );
        let mut l2 = 0.0;
        for j in 0..d {
            l2 += w[j] * w[j];
            grad[j] += l2_reg * w[j];
            hess[j * p + j] += l2_reg;
        }
        loss += 0.5 * l2_reg * l2;
        (loss, grad, hess)
    };

    let to_linear = |th: &[f64]| -> LinearModel {
        let w_eff: Vec<f64> = (0..d).map(|j| th[j] * inv_sd[j]).collect();
        let b_eff = th[d] - (0..d).map(|j| w_eff[j] * mu[j]).sum::<f64>();
        LinearModel { w_eff, b_eff }
    };

    let eval_loss = |th: &[f64]| -> f64 {
        let mdl = to_linear(th);
        let dl: f64 = (0..n_samples.div_ceil(blk))
            .into_par_iter()
            .map(|bi| {
                let mut ll = 0.0;
                mat.for_each_row(bi * blk, ((bi + 1) * blk).min(n_samples), |r, feat| {
                    let eta = mdl.score(feat);
                    ll += softplus(eta) - if y[r] { eta } else { 0.0 };
                });
                ll
            })
            .sum();
        dl + 0.5 * l2_reg * th[..d].iter().map(|&v| v * v).sum::<f64>()
    };

    let (mut loss, mut grad, mut hess) = eval_gh(&theta, &mut post);
    let mut valid = true;
    for _ in 0..100 {
        let mg = grad.iter().map(|v| v.abs()).fold(0.0, f64::max);
        if mg < 1e-5 && mg * inv_n < 1e-8 {
            break;
        }
        let mut step = solve_newton_step(&hess, &grad, p);
        let mut gd: f64 = grad.iter().zip(&step).map(|(g, s)| g * s).sum();
        if gd >= 0.0 || !gd.is_finite() {
            for j in 0..p {
                step[j] = -grad[j];
            }
            gd = -grad.iter().map(|g| g * g).sum::<f64>();
        }
        if 0.5 * (-gd) * inv_n < 1e-12 {
            break;
        }
        let mut trial: Vec<f64> = (0..p).map(|j| theta[j] + step[j]).collect();
        let (tl, tg, th) = eval_gh(&trial, &mut post);
        if tl <= loss + 1e-4 * gd {
            (theta, loss, grad, hess, valid) = (trial, tl, tg, th, true);
            if step.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1e-10 {
                break;
            }
            continue;
        }
        valid = false;
        let (mut alpha, mut ok) = (0.5, false);
        for _ in 0..29 {
            for j in 0..p {
                trial[j] = theta[j] + alpha * step[j];
            }
            if eval_loss(&trial) <= loss + 1e-4 * alpha * gd {
                (theta, ok) = (trial, true);
                break;
            }
            alpha *= 0.5;
        }
        if !ok {
            break;
        }
        (loss, grad, hess) = eval_gh(&theta, &mut post);
        valid = true;
        if step.iter().map(|v| (alpha * v).abs()).fold(0.0, f64::max) < 1e-10 {
            break;
        }
    }

    let mdl = to_linear(&theta);
    if !mdl.b_eff.is_finite() || mdl.w_eff.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if !valid {
        post.par_chunks_mut(blk)
            .enumerate()
            .for_each(|(bi, chunk)| {
                let s = bi * blk;
                mat.for_each_row(s, s + chunk.len(), |r, feat| chunk[r - s] = mdl.score(feat));
            });
    }
    Some((mdl, post))
}

pub fn fit_dense_logreg(
    x: &[f64],
    y: &[bool],
    n_samples: usize,
    d: usize,
    l2_reg: f64,
) -> Option<LinearModel> {
    if x.len() != n_samples * d {
        return None;
    }
    fit_logreg(
        &DenseRows {
            data: x,
            n_samples,
            d,
        },
        y,
        l2_reg,
    )
    .map(|(m, _)| m)
}
