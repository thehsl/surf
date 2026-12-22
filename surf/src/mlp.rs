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
            let z = self.b1[h]
                + self.w1[h * d..(h + 1) * d]
                    .iter()
                    .zip(x)
                    .map(|(&w, &v)| w * v)
                    .sum::<f64>();
            if z > 0.0 {
                out += self.w2[h] * z;
            }
        }
        out
    }
}

fn mean_inv_std<M: RowSource>(mat: &M) -> (Vec<f64>, Vec<f64>) {
    let (n, d, blk) = (mat.nrows(), mat.ncols(), 4096usize);
    let (tot, mu, m2) = (0..n.div_ceil(blk))
        .into_par_iter()
        .fold(
            || (0usize, vec![0.0; d], vec![0.0; d]),
            |(mut cnt, mut mean, mut m2), b| {
                mat.for_each_row(b * blk, ((b + 1) * blk).min(n), |_, f| {
                    cnt += 1;
                    let inv = 1.0 / cnt as f64;
                    for j in 0..d {
                        let del = f[j] - mean[j];
                        mean[j] += del * inv;
                        m2[j] += del * (f[j] - mean[j]);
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
                let nt = (na + nb) as f64;
                let (r, fac) = (nb as f64 / nt, (na as f64 * nb as f64) / nt);
                for j in 0..d {
                    let del = mb[j] - ma[j];
                    ma[j] += del * r;
                    m2a[j] += m2b[j] + del * del * fac;
                }
                (na + nb, ma, m2a)
            },
        );
    let inv_n = 1.0 / tot.max(1) as f64;
    let inv_sd = m2
        .iter()
        .map(|&s| {
            let sd = (s * inv_n).sqrt();
            if sd == 0.0 { 1.0 } else { 1.0 / sd }
        })
        .collect();
    (mu, inv_sd)
}

fn batch_grad(sub: &[usize], x_std: &[f32], y: &[bool], p: &[f64], d: usize) -> Vec<f64> {
    let (b1_off, w2_off, b2_off) = (MLP_HIDDEN * d, MLP_HIDDEN * (d + 1), MLP_HIDDEN * (d + 2));
    let mut g = vec![0.0f64; b2_off + 1];
    let mut h_act = [0.0f64; MLP_HIDDEN];
    for &idx in sub {
        let x = &x_std[idx * d..(idx + 1) * d];
        let mut logit = p[b2_off];
        for h in 0..MLP_HIDDEN {
            let mut z = p[b1_off + h];
            for i in 0..d {
                z += p[h * d + i] * x[i] as f64;
            }
            h_act[h] = z.max(0.0);
            logit += p[w2_off + h] * h_act[h];
        }
        let diff = sigmoid(logit) - if y[idx] { 1.0 } else { 0.0 };
        g[b2_off] += diff;
        for h in 0..MLP_HIDDEN {
            let a = h_act[h];
            if a > 0.0 {
                g[w2_off + h] += diff * a;
                let dh = diff * p[w2_off + h];
                g[b1_off + h] += dh;
                let grow = &mut g[h * d..(h + 1) * d];
                for i in 0..d {
                    grow[i] += dh * x[i] as f64;
                }
            }
        }
    }
    g
}

pub fn fit_mlp<M: RowSource>(
    mat: &M,
    y: &[bool],
    l2_reg: f64,
    epochs: usize,
    seed: u64,
) -> Option<MlpModel> {
    let (n, d) = (mat.nrows(), mat.ncols());
    let n_pos = y.iter().filter(|&&v| v).count();
    let n_neg = n.saturating_sub(n_pos);
    if n < 4 || d == 0 || y.len() != n || n_pos == 0 || n_neg == 0 {
        return None;
    }

    let (mu, inv_sd) = mean_inv_std(mat);
    let mut x_std = vec![0.0f32; n * d];
    x_std
        .par_chunks_mut(4096 * d)
        .enumerate()
        .for_each(|(bi, chunk)| {
            let start = bi * 4096;
            mat.for_each_row(start, start + chunk.len() / d, |r, f| {
                let dst = &mut chunk[(r - start) * d..(r - start + 1) * d];
                for j in 0..d {
                    dst[j] = ((f[j] - mu[j]) * inv_sd[j]) as f32;
                }
            });
        });

    let (b1_off, w2_off, b2_off) = (MLP_HIDDEN * d, MLP_HIDDEN * (d + 1), MLP_HIDDEN * (d + 2));
    let n_p = b2_off + 1;
    let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
    let mut p = vec![0.0f64; n_p];
    let (s1, s2) = ((2.0 / d as f64).sqrt(), 0.05 / (MLP_HIDDEN as f64).sqrt());
    for v in &mut p[..b1_off] {
        *v = next_uniform(&mut rng) * s1;
    }
    for v in &mut p[w2_off..b2_off] {
        *v = next_uniform(&mut rng) * s2;
    }
    p[b2_off] = (n_pos as f64 / n_neg as f64).ln();

    let (mut m, mut v) = (vec![0.0f64; n_p], vec![0.0f64; n_p]);
    let batch_sz = (n / 64).clamp(64, 8192);
    let n_ep = epochs.max(1);
    let total_steps = (n_ep * n.div_ceil(batch_sz)).max(1) as f64;
    let (beta1, beta2, eps, lr_max, lr_min) = (0.9f64, 0.999f64, 1e-8f64, 1.5e-2f64, 5e-4f64);
    let (mut order, mut step): (Vec<usize>, usize) = ((0..n).collect(), 0);

    for _ in 0..n_ep {
        for i in (1..n).rev() {
            order.swap(i, (splitmix64(&mut rng) as usize) % (i + 1));
        }
        for batch in order.chunks(batch_sz) {
            step += 1;
            let lr = lr_min
                + 0.5
                    * (lr_max - lr_min)
                    * (1.0 + (std::f64::consts::PI * (step as f64 - 1.0) / total_steps).cos());
            let grad = batch
                .par_chunks((batch.len() / 16).max(256))
                .map(|sub| batch_grad(sub, &x_std, y, &p, d))
                .reduce(
                    || vec![0.0f64; n_p],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b) {
                            *x += y;
                        }
                        a
                    },
                );
            let inv_b = 1.0 / batch.len() as f64;
            let slr = lr * (1.0 - beta2.powi(step as i32)).sqrt() / (1.0 - beta1.powi(step as i32));
            for k in 0..n_p {
                let reg = if k < b1_off || (k >= w2_off && k < b2_off) {
                    l2_reg * p[k]
                } else {
                    0.0
                };
                let gk = grad[k] * inv_b + reg;
                m[k] = beta1 * m[k] + (1.0 - beta1) * gk;
                v[k] = beta2 * v[k] + (1.0 - beta2) * gk * gk;
                p[k] -= slr * m[k] / (v[k].sqrt() + eps);
            }
        }
    }

    let mut w1 = vec![0.0f64; b1_off];
    let mut b1 = [0.0f64; MLP_HIDDEN];
    for h in 0..MLP_HIDDEN {
        let mut shift = 0.0;
        for i in 0..d {
            let we = p[h * d + i] * inv_sd[i];
            w1[h * d + i] = we;
            shift += we * mu[i];
        }
        b1[h] = p[b1_off + h] - shift;
    }
    let w2 = std::array::from_fn(|h| p[w2_off + h]);
    let b2 = p[b2_off];
    (b2.is_finite() && w2.iter().chain(&b1).chain(&w1).all(|x| x.is_finite())).then_some(MlpModel {
        in_dim: d,
        w1,
        b1,
        w2,
        b2,
    })
}
