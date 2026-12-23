use rayon::prelude::*;

pub const MLP_HIDDEN: usize = 64;

pub trait RowSource: Sync {
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    fn for_each_row<F: FnMut(usize, &[f64])>(&self, start: usize, end: usize, f: F);
}

#[inline]
pub(crate) fn splitmix64(state: &mut u64) -> u64 {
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
    input_dim: usize,
    w1: Vec<f64>,
    b1: [f64; MLP_HIDDEN],
    w2: [f64; MLP_HIDDEN],
    b2: f64,
}

impl MlpModel {
    #[inline]
    pub fn score(&self, x: &[f64]) -> f64 {
        let hidden = self.project_slice(x, 0, true);
        self.b2
            + hidden
                .iter()
                .zip(&self.w2)
                .filter_map(|(&z, &w)| (z > 0.0).then_some(w * z))
                .sum::<f64>()
    }

    #[inline]
    pub fn project_slice(&self, x: &[f64], col_offset: usize, add_bias: bool) -> [f64; MLP_HIDDEN] {
        let input_dim = self.input_dim;
        let len = x.len();
        std::array::from_fn(|h| {
            let row = &self.w1[h * input_dim + col_offset..h * input_dim + col_offset + len];
            let mut preact = if add_bias { self.b1[h] } else { 0.0 };
            for i in 0..len {
                preact += row[i] * x[i];
            }
            preact
        })
    }

    #[inline]
    pub fn score_from_preact(
        &self,
        lhs_preact: &[f64; MLP_HIDDEN],
        rhs_preact: &[f64; MLP_HIDDEN],
    ) -> f64 {
        let mut out = self.b2;
        for h in 0..MLP_HIDDEN {
            let preact = lhs_preact[h] + rhs_preact[h];
            if preact > 0.0 {
                out += self.w2[h] * preact;
            }
        }
        out
    }
}

fn mean_inv_std<M: RowSource>(rows: &M) -> (Vec<f64>, Vec<f64>) {
    let (n_rows, n_cols, block_size) = (rows.nrows(), rows.ncols(), 4096usize);
    let (total, mean, m2) = (0..n_rows.div_ceil(block_size))
        .into_par_iter()
        .fold(
            || (0usize, vec![0.0; n_cols], vec![0.0; n_cols]),
            |(mut count, mut mean, mut m2), block_idx| {
                rows.for_each_row(
                    block_idx * block_size,
                    ((block_idx + 1) * block_size).min(n_rows),
                    |_, feat| {
                        count += 1;
                        let inv_count = 1.0 / count as f64;
                        for col in 0..n_cols {
                            let delta = feat[col] - mean[col];
                            mean[col] += delta * inv_count;
                            m2[col] += delta * (feat[col] - mean[col]);
                        }
                    },
                );
                (count, mean, m2)
            },
        )
        .reduce(
            || (0usize, vec![0.0; n_cols], vec![0.0; n_cols]),
            |(count_a, mut mean_a, mut m2_a), (count_b, mean_b, m2_b)| {
                if count_a == 0 {
                    return (count_b, mean_b, m2_b);
                }
                if count_b == 0 {
                    return (count_a, mean_a, m2_a);
                }
                let n_total = (count_a + count_b) as f64;
                let (ratio, factor) = (
                    count_b as f64 / n_total,
                    (count_a as f64 * count_b as f64) / n_total,
                );
                for col in 0..n_cols {
                    let delta = mean_b[col] - mean_a[col];
                    mean_a[col] += delta * ratio;
                    m2_a[col] += m2_b[col] + delta * delta * factor;
                }
                (count_a + count_b, mean_a, m2_a)
            },
        );
    let inv_n = 1.0 / total.max(1) as f64;
    let inv_std = m2
        .iter()
        .map(|&sum_sq| {
            let std_dev = (sum_sq * inv_n).sqrt();
            if std_dev == 0.0 { 1.0 } else { 1.0 / std_dev }
        })
        .collect();
    (mean, inv_std)
}

fn batch_grad(
    batch_indices: &[usize],
    standardized: &[f32],
    labels: &[bool],
    params: &[f64],
    n_cols: usize,
) -> Vec<f64> {
    let (b1_off, w2_off, b2_off) = (
        MLP_HIDDEN * n_cols,
        MLP_HIDDEN * (n_cols + 1),
        MLP_HIDDEN * (n_cols + 2),
    );
    let mut grad = vec![0.0f64; b2_off + 1];
    let mut hidden_act = [0.0f64; MLP_HIDDEN];
    for &row_idx in batch_indices {
        let row = &standardized[row_idx * n_cols..(row_idx + 1) * n_cols];
        let mut logit = params[b2_off];
        for h in 0..MLP_HIDDEN {
            let mut preact = params[b1_off + h];
            for col in 0..n_cols {
                preact += params[h * n_cols + col] * row[col] as f64;
            }
            hidden_act[h] = preact.max(0.0);
            logit += params[w2_off + h] * hidden_act[h];
        }
        let err = sigmoid(logit) - if labels[row_idx] { 1.0 } else { 0.0 };
        grad[b2_off] += err;
        for h in 0..MLP_HIDDEN {
            let act = hidden_act[h];
            if act > 0.0 {
                grad[w2_off + h] += err * act;
                let grad_hidden = err * params[w2_off + h];
                grad[b1_off + h] += grad_hidden;
                let grad_row = &mut grad[h * n_cols..(h + 1) * n_cols];
                for col in 0..n_cols {
                    grad_row[col] += grad_hidden * row[col] as f64;
                }
            }
        }
    }
    grad
}

pub fn fit_mlp<M: RowSource>(
    rows: &M,
    labels: &[bool],
    l2_reg: f64,
    epochs: usize,
    seed: u64,
) -> Option<MlpModel> {
    let (n_rows, n_cols) = (rows.nrows(), rows.ncols());
    let n_pos = labels.iter().filter(|&&is_pos| is_pos).count();
    let n_neg = n_rows.saturating_sub(n_pos);
    if n_rows < 4 || n_cols == 0 || labels.len() != n_rows || n_pos == 0 || n_neg == 0 {
        return None;
    }

    let (mean, inv_std) = mean_inv_std(rows);
    let mut standardized = vec![0.0f32; n_rows * n_cols];
    standardized
        .par_chunks_mut(4096 * n_cols)
        .enumerate()
        .for_each(|(block_idx, chunk)| {
            let start = block_idx * 4096;
            rows.for_each_row(start, start + chunk.len() / n_cols, |row_idx, feat| {
                let dst = &mut chunk[(row_idx - start) * n_cols..(row_idx - start + 1) * n_cols];
                for col in 0..n_cols {
                    dst[col] = ((feat[col] - mean[col]) * inv_std[col]) as f32;
                }
            });
        });

    let (b1_off, w2_off, b2_off) = (
        MLP_HIDDEN * n_cols,
        MLP_HIDDEN * (n_cols + 1),
        MLP_HIDDEN * (n_cols + 2),
    );
    let n_params = b2_off + 1;
    let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
    let mut params = vec![0.0f64; n_params];
    let (init_scale1, init_scale2) = (
        (2.0 / n_cols as f64).sqrt(),
        0.05 / (MLP_HIDDEN as f64).sqrt(),
    );
    for param in &mut params[..b1_off] {
        *param = next_uniform(&mut rng) * init_scale1;
    }
    for param in &mut params[w2_off..b2_off] {
        *param = next_uniform(&mut rng) * init_scale2;
    }
    params[b2_off] = (n_pos as f64 / n_neg as f64).ln();

    let (mut moment1, mut moment2) = (vec![0.0f64; n_params], vec![0.0f64; n_params]);
    let batch_size = (n_rows / 64).clamp(64, 8192);
    let n_epochs = epochs.max(1);
    let total_steps = (n_epochs * n_rows.div_ceil(batch_size)).max(1) as f64;
    let (beta1, beta2, eps, lr_max, lr_min) = (0.9f64, 0.999f64, 1e-8f64, 1.5e-2f64, 5e-4f64);
    let (mut order, mut step): (Vec<usize>, usize) = ((0..n_rows).collect(), 0);

    for _ in 0..n_epochs {
        for i in (1..n_rows).rev() {
            order.swap(i, (splitmix64(&mut rng) as usize) % (i + 1));
        }
        for batch in order.chunks(batch_size) {
            step += 1;
            let lr = lr_min
                + 0.5
                    * (lr_max - lr_min)
                    * (1.0 + (std::f64::consts::PI * (step as f64 - 1.0) / total_steps).cos());
            let grad = batch
                .par_chunks((batch.len() / 16).max(256))
                .map(|sub_batch| batch_grad(sub_batch, &standardized, labels, &params, n_cols))
                .reduce(
                    || vec![0.0f64; n_params],
                    |mut acc, part| {
                        for (dst, src) in acc.iter_mut().zip(part) {
                            *dst += src;
                        }
                        acc
                    },
                );
            let inv_batch = 1.0 / batch.len() as f64;
            let step_lr =
                lr * (1.0 - beta2.powi(step as i32)).sqrt() / (1.0 - beta1.powi(step as i32));
            for k in 0..n_params {
                let reg = if k < b1_off || (k >= w2_off && k < b2_off) {
                    l2_reg * params[k]
                } else {
                    0.0
                };
                let grad_k = grad[k] * inv_batch + reg;
                moment1[k] = beta1 * moment1[k] + (1.0 - beta1) * grad_k;
                moment2[k] = beta2 * moment2[k] + (1.0 - beta2) * grad_k * grad_k;
                params[k] -= step_lr * moment1[k] / (moment2[k].sqrt() + eps);
            }
        }
    }

    let mut w1 = vec![0.0f64; b1_off];
    let mut b1 = [0.0f64; MLP_HIDDEN];
    for h in 0..MLP_HIDDEN {
        let mut shift = 0.0;
        for col in 0..n_cols {
            let scaled_w = params[h * n_cols + col] * inv_std[col];
            w1[h * n_cols + col] = scaled_w;
            shift += scaled_w * mean[col];
        }
        b1[h] = params[b1_off + h] - shift;
    }
    let w2 = std::array::from_fn(|h| params[w2_off + h]);
    let b2 = params[b2_off];
    (b2.is_finite() && w2.iter().chain(&b1).chain(&w1).all(|val| val.is_finite())).then_some(
        MlpModel {
            input_dim: n_cols,
            w1,
            b1,
            w2,
            b2,
        },
    )
}
