use rayon::prelude::*;

pub const MLP_HIDDEN: usize = 64;

pub trait RowSource: Sync {
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    fn for_each_row<F: FnMut(usize, &[f64])>(&self, start: usize, end: usize, f: F);
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn next_uniform(state: &mut u64) -> f64 {
    ((splitmix64(state) >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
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

#[derive(Clone, Debug)]
pub struct MlpModel {
    in_dim: usize,
    w1: Vec<f64>,
    b1: [f64; MLP_HIDDEN],
    w2: [f64; MLP_HIDDEN],
    b2: f64,
}

impl MlpModel {
    #[inline]
    pub fn score(&self, x: &[f64]) -> f64 {
        let d = self.in_dim;
        let mut out = self.b2;
        for h in 0..MLP_HIDDEN {
            let row = &self.w1[h * d..(h + 1) * d];
            let mut z = self.b1[h];
            for i in 0..d {
                z += row[i] * x[i];
            }
            if z > 0.0 {
                out += self.w2[h] * z;
            }
        }
        out
    }

    #[inline]
    pub fn project_slice(&self, x: &[f64], col_offset: usize, add_bias: bool) -> [f64; MLP_HIDDEN] {
        let d = self.in_dim;
        let len = x.len();
        std::array::from_fn(|h| {
            let row = &self.w1[h * d + col_offset..h * d + col_offset + len];
            let mut z = if add_bias { self.b1[h] } else { 0.0 };
            for i in 0..len {
                z += row[i] * x[i];
            }
            z
        })
    }

    #[inline]
    pub fn score_from_preact(&self, hx: &[f64; MLP_HIDDEN], hy: &[f64; MLP_HIDDEN]) -> f64 {
        let mut out = self.b2;
        for h in 0..MLP_HIDDEN {
            let z = hx[h] + hy[h];
            if z > 0.0 {
                out += self.w2[h] * z;
            }
        }
        out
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

pub fn fit_mlp<M: RowSource>(
    mat: &M,
    y: &[bool],
    l2_reg: f64,
    epochs: usize,
    seed: u64,
) -> Option<MlpModel> {
    let (n_samples, d) = (mat.nrows(), mat.ncols());
    if n_samples < 4 || d == 0 || y.len() != n_samples {
        return None;
    }
    let n_pos = y.iter().filter(|&&v| v).count();
    let n_neg = n_samples - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return None;
    }

    let (mu, inv_sd) = compute_mean_inv_std(mat);
    let mut x_std = vec![0.0f32; n_samples * d];
    let blk = 4096usize;
    x_std
        .par_chunks_mut(blk * d)
        .enumerate()
        .for_each(|(bi, chunk)| {
            let start = bi * blk;
            let count = chunk.len() / d;
            mat.for_each_row(start, start + count, |r, feat| {
                let dst = &mut chunk[(r - start) * d..(r - start + 1) * d];
                for j in 0..d {
                    dst[j] = ((feat[j] - mu[j]) * inv_sd[j]) as f32;
                }
            });
        });

    let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
    let w1_scale = (2.0 / d as f64).sqrt();
    let w2_scale = 0.05 / (MLP_HIDDEN as f64).sqrt();
    let mut w1 = vec![0.0f64; MLP_HIDDEN * d];
    for v in &mut w1 {
        *v = next_uniform(&mut rng) * w1_scale;
    }
    let mut b1 = [0.0f64; MLP_HIDDEN];
    let mut w2: [f64; MLP_HIDDEN] = std::array::from_fn(|_| next_uniform(&mut rng) * w2_scale);
    let mut b2 = (n_pos as f64 / n_neg as f64).ln();

    let mut m_w1 = vec![0.0f64; MLP_HIDDEN * d];
    let mut v_w1 = vec![0.0f64; MLP_HIDDEN * d];
    let mut m_b1 = [0.0f64; MLP_HIDDEN];
    let mut v_b1 = [0.0f64; MLP_HIDDEN];
    let mut m_w2 = [0.0f64; MLP_HIDDEN];
    let mut v_w2 = [0.0f64; MLP_HIDDEN];
    let (mut m_b2, mut v_b2) = (0.0f64, 0.0f64);

    let batch_size = (n_samples / 64).clamp(64, 8192);
    let n_epochs = epochs.max(1);
    let n_batches = n_samples.div_ceil(batch_size);
    let total_steps = (n_epochs * n_batches).max(1) as f64;
    let (beta1, beta2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let (lr_max, lr_min) = (1.5e-2f64, 5e-4f64);
    let mut order: Vec<usize> = (0..n_samples).collect();
    let mut step = 0usize;

    for _ in 0..n_epochs {
        for i in (1..n_samples).rev() {
            let j = (splitmix64(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }
        for batch in order.chunks(batch_size) {
            step += 1;
            let progress = (step as f64 - 1.0) / total_steps;
            let lr =
                lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (std::f64::consts::PI * progress).cos());
            let inv_b = 1.0 / batch.len() as f64;

            let chunk_sz = (batch.len() / 16).max(256);
            let (gw1, gb1, gw2, gb2) = batch
                .par_chunks(chunk_sz)
                .fold(
                    || {
                        (
                            vec![0.0f64; MLP_HIDDEN * d],
                            [0.0f64; MLP_HIDDEN],
                            [0.0f64; MLP_HIDDEN],
                            0.0f64,
                        )
                    },
                    |(mut gw1, mut gb1, mut gw2, mut gb2), sub| {
                        let mut h_act = [0.0f64; MLP_HIDDEN];
                        for &idx in sub {
                            let x = &x_std[idx * d..(idx + 1) * d];
                            let mut logit = b2;
                            for h in 0..MLP_HIDDEN {
                                let row = &w1[h * d..(h + 1) * d];
                                let mut z = b1[h];
                                for i in 0..d {
                                    z += row[i] * x[i] as f64;
                                }
                                if z > 0.0 {
                                    h_act[h] = z;
                                    logit += w2[h] * z;
                                } else {
                                    h_act[h] = 0.0;
                                }
                            }
                            let diff = sigmoid(logit) - if y[idx] { 1.0 } else { 0.0 };
                            gb2 += diff;
                            for h in 0..MLP_HIDDEN {
                                let a = h_act[h];
                                if a > 0.0 {
                                    gw2[h] += diff * a;
                                    let dh = diff * w2[h];
                                    gb1[h] += dh;
                                    let grow = &mut gw1[h * d..(h + 1) * d];
                                    for i in 0..d {
                                        grow[i] += dh * x[i] as f64;
                                    }
                                }
                            }
                        }
                        (gw1, gb1, gw2, gb2)
                    },
                )
                .reduce(
                    || {
                        (
                            vec![0.0f64; MLP_HIDDEN * d],
                            [0.0f64; MLP_HIDDEN],
                            [0.0f64; MLP_HIDDEN],
                            0.0f64,
                        )
                    },
                    |(mut g1a, mut b1a, mut g2a, b2a), (g1b, b1b, g2b, b2b)| {
                        for k in 0..g1a.len() {
                            g1a[k] += g1b[k];
                        }
                        for h in 0..MLP_HIDDEN {
                            b1a[h] += b1b[h];
                            g2a[h] += g2b[h];
                        }
                        (g1a, b1a, g2a, b2a + b2b)
                    },
                );

            let bc1 = 1.0 - beta1.powi(step as i32);
            let bc2 = 1.0 - beta2.powi(step as i32);
            let step_lr = lr * bc2.sqrt() / bc1;

            for k in 0..w1.len() {
                let g = gw1[k] * inv_b + l2_reg * w1[k];
                m_w1[k] = beta1 * m_w1[k] + (1.0 - beta1) * g;
                v_w1[k] = beta2 * v_w1[k] + (1.0 - beta2) * g * g;
                w1[k] -= step_lr * m_w1[k] / (v_w1[k].sqrt() + eps);
            }
            for h in 0..MLP_HIDDEN {
                let gb = gb1[h] * inv_b;
                m_b1[h] = beta1 * m_b1[h] + (1.0 - beta1) * gb;
                v_b1[h] = beta2 * v_b1[h] + (1.0 - beta2) * gb * gb;
                b1[h] -= step_lr * m_b1[h] / (v_b1[h].sqrt() + eps);

                let g2 = gw2[h] * inv_b + l2_reg * w2[h];
                m_w2[h] = beta1 * m_w2[h] + (1.0 - beta1) * g2;
                v_w2[h] = beta2 * v_w2[h] + (1.0 - beta2) * g2 * g2;
                w2[h] -= step_lr * m_w2[h] / (v_w2[h].sqrt() + eps);
            }
            let g_b2 = gb2 * inv_b;
            m_b2 = beta1 * m_b2 + (1.0 - beta1) * g_b2;
            v_b2 = beta2 * v_b2 + (1.0 - beta2) * g_b2 * g_b2;
            b2 -= step_lr * m_b2 / (v_b2.sqrt() + eps);
        }
    }

    let mut w1_eff = vec![0.0f64; MLP_HIDDEN * d];
    let mut b1_eff = [0.0f64; MLP_HIDDEN];
    for h in 0..MLP_HIDDEN {
        let mut shift = 0.0;
        for i in 0..d {
            let we = w1[h * d + i] * inv_sd[i];
            w1_eff[h * d + i] = we;
            shift += we * mu[i];
        }
        b1_eff[h] = b1[h] - shift;
    }

    if !b2.is_finite()
        || w2.iter().any(|v| !v.is_finite())
        || b1_eff.iter().any(|v| !v.is_finite())
        || w1_eff.iter().any(|v| !v.is_finite())
    {
        return None;
    }

    Some(MlpModel {
        in_dim: d,
        w1: w1_eff,
        b1: b1_eff,
        w2,
        b2,
    })
}
