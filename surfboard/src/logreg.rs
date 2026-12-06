use rayon::prelude::*;

use crate::cwt::CwtKernels;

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
            let mut sum = a[i * n + j];
            let li = &l[i * n..i * n + j];
            let lj = &l[j * n..j * n + j];
            for k in 0..j {
                sum -= li[k] * lj[k];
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
        let li = &l[i * n..i * n + i];
        for j in 0..i {
            sum -= li[j] * y[j];
        }
        y[i] = sum / l[i * n + i];
    }

    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for j in (i + 1)..n {
            sum -= l[j * n + i] * x[j];
        }
        x[i] = sum / l[i * n + i];
    }

    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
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

pub struct SiteFeatures<'a> {
    pub segments: &'a [(&'a [u8], &'a [i64], usize)],
    pub kernels: &'a CwtKernels,
    pub n_samples: usize,
    pub d: usize,
    pub pos_offset: i64,
}

impl<'a> SiteFeatures<'a> {
    #[inline]
    fn for_each_row_in_range<F>(&self, start: usize, end: usize, mut f: F)
    where
        F: FnMut(usize, &[f32]),
    {
        let mut feat = vec![0.0f32; self.d];
        let mut row = start;
        let mut seg_idx = self
            .segments
            .partition_point(|&(_, pos, off)| off + pos.len() <= row);
        while row < end {
            let (tx, pos, off) = self.segments[seg_idx];
            let take_end = end.min(off + pos.len());
            for r in row..take_end {
                let local = r - off;
                self.kernels
                    .eval_site_features_2bp(tx, pos[local] + self.pos_offset, &mut feat);
                f(r, &feat);
            }
            row = take_end;
            seg_idx += 1;
        }
    }
}

#[inline]
fn dsyrk_tile<const B: usize>(zw: &[f64], count: usize, p: usize, hess_upper: &mut [f64]) {
    let mut j = 0usize;
    while j + 4 <= p {
        let r0 = &zw[j * B..j * B + count];
        let r1 = &zw[(j + 1) * B..(j + 1) * B + count];
        let r2 = &zw[(j + 2) * B..(j + 2) * B + count];
        let r3 = &zw[(j + 3) * B..(j + 3) * B + count];

        let (mut d00, mut d01, mut d02, mut d03) = (0.0, 0.0, 0.0, 0.0);
        let (mut d11, mut d12, mut d13) = (0.0, 0.0, 0.0);
        let (mut d22, mut d23, mut d33) = (0.0, 0.0, 0.0);
        for t in 0..count {
            let a0 = r0[t];
            let a1 = r1[t];
            let a2 = r2[t];
            let a3 = r3[t];
            d00 += a0 * a0;
            d01 += a0 * a1;
            d02 += a0 * a2;
            d03 += a0 * a3;
            d11 += a1 * a1;
            d12 += a1 * a2;
            d13 += a1 * a3;
            d22 += a2 * a2;
            d23 += a2 * a3;
            d33 += a3 * a3;
        }
        hess_upper[j * p + j] += d00;
        hess_upper[j * p + j + 1] += d01;
        hess_upper[j * p + j + 2] += d02;
        hess_upper[j * p + j + 3] += d03;
        hess_upper[(j + 1) * p + j + 1] += d11;
        hess_upper[(j + 1) * p + j + 2] += d12;
        hess_upper[(j + 1) * p + j + 3] += d13;
        hess_upper[(j + 2) * p + j + 2] += d22;
        hess_upper[(j + 2) * p + j + 3] += d23;
        hess_upper[(j + 3) * p + j + 3] += d33;

        let mut k = j + 4;
        while k + 4 <= p {
            let c0 = &zw[k * B..k * B + count];
            let c1 = &zw[(k + 1) * B..(k + 1) * B + count];
            let c2 = &zw[(k + 2) * B..(k + 2) * B + count];
            let c3 = &zw[(k + 3) * B..(k + 3) * B + count];

            let (mut s00, mut s01, mut s02, mut s03) = (0.0, 0.0, 0.0, 0.0);
            let (mut s10, mut s11, mut s12, mut s13) = (0.0, 0.0, 0.0, 0.0);
            let (mut s20, mut s21, mut s22, mut s23) = (0.0, 0.0, 0.0, 0.0);
            let (mut s30, mut s31, mut s32, mut s33) = (0.0, 0.0, 0.0, 0.0);
            for t in 0..count {
                let a0 = r0[t];
                let a1 = r1[t];
                let a2 = r2[t];
                let a3 = r3[t];
                let b0 = c0[t];
                let b1 = c1[t];
                let b2 = c2[t];
                let b3 = c3[t];
                s00 += a0 * b0;
                s01 += a0 * b1;
                s02 += a0 * b2;
                s03 += a0 * b3;
                s10 += a1 * b0;
                s11 += a1 * b1;
                s12 += a1 * b2;
                s13 += a1 * b3;
                s20 += a2 * b0;
                s21 += a2 * b1;
                s22 += a2 * b2;
                s23 += a2 * b3;
                s30 += a3 * b0;
                s31 += a3 * b1;
                s32 += a3 * b2;
                s33 += a3 * b3;
            }
            let b0 = j * p + k;
            let b1 = (j + 1) * p + k;
            let b2 = (j + 2) * p + k;
            let b3 = (j + 3) * p + k;
            hess_upper[b0] += s00;
            hess_upper[b0 + 1] += s01;
            hess_upper[b0 + 2] += s02;
            hess_upper[b0 + 3] += s03;
            hess_upper[b1] += s10;
            hess_upper[b1 + 1] += s11;
            hess_upper[b1 + 2] += s12;
            hess_upper[b1 + 3] += s13;
            hess_upper[b2] += s20;
            hess_upper[b2 + 1] += s21;
            hess_upper[b2 + 2] += s22;
            hess_upper[b2 + 3] += s23;
            hess_upper[b3] += s30;
            hess_upper[b3 + 1] += s31;
            hess_upper[b3 + 2] += s32;
            hess_upper[b3 + 3] += s33;

            k += 4;
        }
        while k < p {
            let ck = &zw[k * B..k * B + count];
            let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
            for t in 0..count {
                let bk = ck[t];
                s0 += r0[t] * bk;
                s1 += r1[t] * bk;
                s2 += r2[t] * bk;
                s3 += r3[t] * bk;
            }
            hess_upper[j * p + k] += s0;
            hess_upper[(j + 1) * p + k] += s1;
            hess_upper[(j + 2) * p + k] += s2;
            hess_upper[(j + 3) * p + k] += s3;
            k += 1;
        }
        j += 4;
    }

    while j < p {
        let rj = &zw[j * B..j * B + count];
        for k in j..p {
            let rk = &zw[k * B..k * B + count];
            let mut s = 0.0;
            for t in 0..count {
                s += rj[t] * rk[t];
            }
            hess_upper[j * p + k] += s;
        }
        j += 1;
    }
}

pub fn compute_mean_inv_std(mat: &SiteFeatures<'_>) -> (Vec<f64>, Vec<f64>) {
    let n_samples = mat.n_samples;
    let d = mat.d;
    let block_rows = 4096usize;
    let n_blocks = (n_samples + block_rows - 1) / block_rows;

    let (total_n, mu, m2) = (0..n_blocks)
        .into_par_iter()
        .fold(
            || (0usize, vec![0.0f64; d], vec![0.0f64; d]),
            |(mut count, mut mean, mut m2), blk| {
                let start = blk * block_rows;
                let end = (start + block_rows).min(n_samples);
                mat.for_each_row_in_range(start, end, |_r, feat| {
                    count += 1;
                    let inv_c = 1.0 / count as f64;
                    for j in 0..d {
                        let x = feat[j] as f64;
                        let delta = x - mean[j];
                        mean[j] += delta * inv_c;
                        let delta2 = x - mean[j];
                        m2[j] += delta * delta2;
                    }
                });
                (count, mean, m2)
            },
        )
        .reduce(
            || (0usize, vec![0.0f64; d], vec![0.0f64; d]),
            |(na, mut ma, mut m2a), (nb, mb, m2b)| {
                if na == 0 {
                    return (nb, mb, m2b);
                }
                if nb == 0 {
                    return (na, ma, m2a);
                }
                let n = na + nb;
                let nb_over_n = nb as f64 / n as f64;
                let factor = (na as f64 * nb as f64) / n as f64;
                for j in 0..d {
                    let delta = mb[j] - ma[j];
                    ma[j] += delta * nb_over_n;
                    m2a[j] += m2b[j] + delta * delta * factor;
                }
                (n, ma, m2a)
            },
        );

    let inv_n = 1.0 / total_n.max(1) as f64;
    let inv_sd: Vec<f64> = m2
        .iter()
        .map(|&s| {
            let sd = (s * inv_n).sqrt();
            if sd == 0.0 { 1.0 } else { 1.0 / sd }
        })
        .collect();

    (mu, inv_sd)
}

fn eval_loss_only(
    mat: &SiteFeatures<'_>,
    y: &[bool],
    mu: &[f64],
    inv_sd: &[f64],
    theta: &[f64],
) -> f64 {
    let n_samples = mat.n_samples;
    let d = mat.d;
    let w = &theta[..d];
    let b = theta[d];
    let w_eff: Vec<f64> = (0..d).map(|j| w[j] * inv_sd[j]).collect();
    let b_eff: f64 = b - (0..d).map(|j| w_eff[j] * mu[j]).sum::<f64>();
    let block_rows = 4096usize;
    let n_blocks = (n_samples + block_rows - 1) / block_rows;

    let data_loss: f64 = (0..n_blocks)
        .into_par_iter()
        .map(|blk| {
            let start = blk * block_rows;
            let end = (start + block_rows).min(n_samples);
            let mut local = 0.0f64;
            mat.for_each_row_in_range(start, end, |r, feat| {
                let mut eta = b_eff;
                for j in 0..d {
                    eta += w_eff[j] * (feat[j] as f64);
                }
                local += softplus(eta) - if y[r] { eta } else { 0.0 };
            });
            local
        })
        .sum();

    let l2: f64 = w.iter().map(|&v| v * v).sum();
    data_loss + 0.5 * l2
}

fn eval_loss_grad_hess(
    mat: &SiteFeatures<'_>,
    y: &[bool],
    mu: &[f64],
    inv_sd: &[f64],
    theta: &[f64],
    post_out: &mut [f64],
) -> (f64, Vec<f64>, Vec<f64>) {
    const TILE_B: usize = 64;
    let d = mat.d;
    let p = d + 1;
    let w = &theta[..d];
    let b = theta[d];
    let block_rows = 4096usize;

    let (mut loss, mut grad, mut hess) = post_out
        .par_chunks_mut(block_rows)
        .enumerate()
        .fold(
            || {
                (
                    0.0f64,
                    vec![0.0f64; p],
                    vec![0.0f64; p * p],
                    vec![0.0f64; p * TILE_B],
                    vec![0.0f64; d],
                )
            },
            |(mut local_loss, mut local_g, mut local_h, mut zw, mut z), (blk, out_chunk)| {
                let start = blk * block_rows;
                let end = start + out_chunk.len();
                let mut tile_cnt = 0usize;
                mat.for_each_row_in_range(start, end, |r, feat| {
                    let mut eta = b;
                    for j in 0..d {
                        let zj = (feat[j] as f64 - mu[j]) * inv_sd[j];
                        z[j] = zj;
                        eta += w[j] * zj;
                    }
                    out_chunk[r - start] = eta;

                    let yi = y[r];
                    local_loss += softplus(eta) - if yi { eta } else { 0.0 };
                    let prob = sigmoid(eta);
                    let resid = prob - if yi { 1.0 } else { 0.0 };
                    let wt = prob * (1.0 - prob);

                    for j in 0..d {
                        local_g[j] += resid * z[j];
                    }
                    local_g[d] += resid;

                    if wt > 1e-24 {
                        let sw = wt.sqrt();
                        for j in 0..d {
                            zw[j * TILE_B + tile_cnt] = sw * z[j];
                        }
                        zw[d * TILE_B + tile_cnt] = sw;
                        tile_cnt += 1;
                        if tile_cnt == TILE_B {
                            dsyrk_tile::<TILE_B>(&zw, TILE_B, p, &mut local_h);
                            tile_cnt = 0;
                        }
                    }
                });
                if tile_cnt > 0 {
                    dsyrk_tile::<TILE_B>(&zw, tile_cnt, p, &mut local_h);
                }
                (local_loss, local_g, local_h, zw, z)
            },
        )
        .map(|(l, g, h, _, _)| (l, g, h))
        .reduce(
            || (0.0f64, vec![0.0f64; p], vec![0.0f64; p * p]),
            |(l1, mut g1, mut h1), (l2, g2, h2)| {
                for i in 0..p {
                    g1[i] += g2[i];
                }
                for i in 0..p {
                    let base = i * p;
                    for j in i..p {
                        h1[base + j] += h2[base + j];
                    }
                }
                (l1 + l2, g1, h1)
            },
        );

    let mut l2 = 0.0f64;
    for j in 0..d {
        l2 += w[j] * w[j];
        grad[j] += w[j];
        hess[j * p + j] += 1.0;
    }
    loss += 0.5 * l2;

    (loss, grad, hess)
}

fn eval_decision_function(
    mat: &SiteFeatures<'_>,
    mu: &[f64],
    inv_sd: &[f64],
    theta: &[f64],
    post_out: &mut [f64],
) {
    let d = mat.d;
    let w = &theta[..d];
    let b = theta[d];
    let w_eff: Vec<f64> = (0..d).map(|j| w[j] * inv_sd[j]).collect();
    let b_eff: f64 = b - (0..d).map(|j| w_eff[j] * mu[j]).sum::<f64>();
    let block_rows = 4096usize;

    post_out
        .par_chunks_mut(block_rows)
        .enumerate()
        .for_each(|(blk, out_chunk)| {
            let start = blk * block_rows;
            let end = start + out_chunk.len();
            mat.for_each_row_in_range(start, end, |r, feat| {
                let mut eta = b_eff;
                for j in 0..d {
                    eta += w_eff[j] * (feat[j] as f64);
                }
                out_chunk[r - start] = eta;
            });
        });
}

pub fn fit_and_decision_function(
    mat: &SiteFeatures<'_>,
    mu: &[f64],
    inv_sd: &[f64],
    y: &[bool],
    n_pos: usize,
    n_neg: usize,
) -> Vec<f64> {
    let n_samples = mat.n_samples;
    let d = mat.d;
    let p = d + 1;
    let mut theta = vec![0.0f64; p];
    theta[d] = (n_pos as f64 / n_neg as f64).ln();

    let inv_n = 1.0 / n_samples as f64;
    let max_iter = 100usize;

    let mut post = vec![0.0f64; n_samples];
    let (mut loss, mut grad, mut hess) = eval_loss_grad_hess(mat, y, mu, inv_sd, &theta, &mut post);
    let mut post_valid = true;

    for _iter in 0..max_iter {
        let max_grad = grad.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        if max_grad < 1e-5 && max_grad * inv_n < 1e-8 {
            break;
        }

        let mut step = solve_newton_step(&hess, &grad, p);
        let mut g_dot_step: f64 = grad.iter().zip(step.iter()).map(|(g, s)| g * s).sum();
        if g_dot_step >= 0.0 || !g_dot_step.is_finite() {
            for j in 0..p {
                step[j] = -grad[j];
            }
            g_dot_step = -grad.iter().map(|g| g * g).sum::<f64>();
        }

        if 0.5 * (-g_dot_step) * inv_n < 1e-12 {
            break;
        }

        let mut trial = vec![0.0f64; p];
        for j in 0..p {
            trial[j] = theta[j] + step[j];
        }
        let (trial_loss, trial_grad, trial_hess) =
            eval_loss_grad_hess(mat, y, mu, inv_sd, &trial, &mut post);
        if trial_loss <= loss + 1e-4 * g_dot_step {
            theta = trial;
            loss = trial_loss;
            grad = trial_grad;
            hess = trial_hess;
            post_valid = true;
            let max_step = step.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            if max_step < 1e-10 {
                break;
            }
            continue;
        }

        post_valid = false;
        let mut alpha = 0.5f64;
        let mut accepted = false;
        for _ in 0..29 {
            for j in 0..p {
                trial[j] = theta[j] + alpha * step[j];
            }
            let bt_loss = eval_loss_only(mat, y, mu, inv_sd, &trial);
            if bt_loss <= loss + 1e-4 * alpha * g_dot_step {
                theta = trial;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }

        let max_step = step
            .iter()
            .map(|v| (alpha * v).abs())
            .fold(0.0f64, f64::max);
        let (new_loss, new_grad, new_hess) =
            eval_loss_grad_hess(mat, y, mu, inv_sd, &theta, &mut post);
        loss = new_loss;
        grad = new_grad;
        hess = new_hess;
        post_valid = true;
        if max_step < 1e-10 {
            break;
        }
    }

    if !post_valid {
        eval_decision_function(mat, mu, inv_sd, &theta, &mut post);
    }
    post
}
