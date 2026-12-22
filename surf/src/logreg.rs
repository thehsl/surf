use rayon::prelude::*;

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

#[inline]
fn logistic_loss(eta: f64, y: bool) -> f64 {
    softplus(eta) - if y { eta } else { 0.0 }
}

#[inline]
fn l2_sq(w: &[f64]) -> f64 {
    w.iter().map(|&v| v * v).sum()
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

fn solve_newton_step(hess_upper: &[f64], grad: &[f64], p: usize) -> Option<Vec<f64>> {
    let mut sym = vec![0.0f64; p * p];
    for i in 0..p {
        for j in i..p {
            let v = hess_upper[i * p + j];
            sym[i * p + j] = v;
            sym[j * p + i] = v;
        }
    }
    let rhs: Vec<f64> = grad.iter().map(|&g| -g).collect();
    cholesky_solve(&sym, &rhs, p)
}

pub trait RowSource: Sync {
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    fn for_each_row<F: FnMut(usize, &[f64])>(&self, start: usize, end: usize, f: F);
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
                || (0.0, vec![0.0; p], vec![0.0; p * p], vec![0.0; p * B]),
                |(mut ll, mut lg, mut lh, mut zw), (bi, chunk)| {
                    let start = bi * blk;
                    let mut tc = 0usize;
                    mat.for_each_row(start, start + chunk.len(), |r, feat| {
                        let mut eta = b;
                        for j in 0..d {
                            eta += w[j] * feat[j];
                        }
                        chunk[r - start] = eta;
                        let yi = y[r];
                        ll += logistic_loss(eta, yi);
                        let prob = sigmoid(eta);
                        let resid = prob - if yi { 1.0 } else { 0.0 };
                        for j in 0..d {
                            lg[j] += resid * feat[j];
                        }
                        lg[d] += resid;
                        let wt = prob * (1.0 - prob);
                        if wt > 1e-24 {
                            let sw = wt.sqrt();
                            for j in 0..d {
                                zw[j * B + tc] = sw * feat[j];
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
                    (ll, lg, lh, zw)
                },
            )
            .map(|(l, g, h, _)| (l, g, h))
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
        for j in 0..d {
            grad[j] += l2_reg * w[j];
            hess[j * p + j] += l2_reg;
        }
        loss += 0.5 * l2_reg * l2_sq(w);
        (loss, grad, hess)
    };

    let to_linear = |th: &[f64]| -> LinearModel {
        LinearModel {
            w_eff: th[..d].to_vec(),
            b_eff: th[d],
        }
    };

    let eval_loss = |th: &[f64]| -> f64 {
        let mdl = to_linear(th);
        let dl: f64 = (0..n_samples.div_ceil(blk))
            .into_par_iter()
            .map(|bi| {
                let mut ll = 0.0;
                mat.for_each_row(bi * blk, ((bi + 1) * blk).min(n_samples), |r, feat| {
                    let eta = mdl.score(feat);
                    ll += logistic_loss(eta, y[r]);
                });
                ll
            })
            .sum();
        dl + 0.5 * l2_reg * l2_sq(&th[..d])
    };

    let (mut loss, mut grad, mut hess) = eval_gh(&theta, &mut post);
    let mut valid = true;
    for _ in 0..100 {
        let mg = grad.iter().map(|v| v.abs()).fold(0.0, f64::max);
        if mg < 1e-5 && mg * inv_n < 1e-8 {
            break;
        }
        let Some(step) = solve_newton_step(&hess, &grad, p) else {
            break;
        };
        let gd: f64 = grad.iter().zip(&step).map(|(g, s)| g * s).sum();
        if gd >= 0.0 || !gd.is_finite() || 0.5 * (-gd) * inv_n < 1e-12 {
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
