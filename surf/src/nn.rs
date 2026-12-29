use std::io::BufRead;
use std::path::Path;

use ndarray::{Array1, Array2, ArrayView2, Axis, s};
use rayon::prelude::*;

use crate::bed::{PredictedSpliceSite, SpliceSiteKind};
use crate::gff3::SiteLabels;
use crate::io::{with_reader, with_writer};
use crate::seq::{PackedSeq, Strand, num_site_positions};
use crate::wavelet::{NUM_MAPPINGS, WaveletConfig, WaveletExtractor};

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
const MIN_CAND: f64 = 0.05;
const BINS: usize = 100;
const HMM_LEN: usize = 2 * (2 + BINS) + 5;
const NEG_INF: f64 = f64::NEG_INFINITY;

pub struct TrainingContig<'a> {
    pub seq: &'a PackedSeq,
    pub strand: Strand,
    pub labels: &'a SiteLabels,
}

#[derive(Clone)]
struct Hist {
    lo: usize,
    hi: usize,
    l0: f64,
    step: f64,
    bins: [f64; BINS],
}

impl Hist {
    fn new(lo: usize, hi: usize, bins: [f64; BINS]) -> Self {
        let l0 = (lo.max(1) as f64).ln();
        let step = ((hi.max(lo + 1) as f64).ln() - l0) / BINS as f64;
        Self {
            lo,
            hi,
            l0,
            step,
            bins,
        }
    }

    fn fit(vals: &mut [usize]) -> Self {
        if vals.is_empty() {
            return Self::new(1, 0, [0.0; BINS]);
        }
        vals.sort_unstable();
        let n = vals.len();
        let lo = vals[(n as f64 * 0.005) as usize].max(1);
        let hi = vals[((n as f64 * 0.995) as usize).min(n - 1)];
        let mut h = Self::new(lo, hi, [0.0; BINS]);
        let mut c = [1.0; BINS];
        for &v in vals.iter().filter(|&&v| v >= lo && v <= hi) {
            c[(((v as f64).ln() - h.l0) / h.step).clamp(0.0, (BINS - 1) as f64) as usize] += 1.0;
        }
        let tot: f64 = c.iter().sum();
        for (b, &cb) in c.iter().enumerate() {
            let w = ((h.l0 + (b + 1) as f64 * h.step).exp() - (h.l0 + b as f64 * h.step).exp())
                .max(1.0);
            h.bins[b] = (cb / tot).ln() - w.ln();
        }
        h
    }

    #[inline]
    fn eval(&self, len: usize) -> f64 {
        if len < self.lo || len > self.hi {
            NEG_INF
        } else {
            self.bins
                [(((len as f64).ln() - self.l0) / self.step).clamp(0.0, (BINS - 1) as f64) as usize]
        }
    }
}

#[inline]
fn lse(a: f64, b: f64) -> f64 {
    if a == NEG_INF {
        b
    } else if b == NEG_INF {
        a
    } else {
        a.max(b) + (-(a - b).abs()).exp().ln_1p()
    }
}

#[derive(Clone)]
struct Hmm {
    intron: Hist,
    exon: Hist,
    p_tr: [f64; 3],
    prior: [f64; 2],
}

impl Hmm {
    fn fit(
        introns: &mut [usize],
        exons: &mut [usize],
        genes: usize,
        total: usize,
        pos: [usize; 2],
    ) -> Option<Self> {
        if introns.is_empty() || total == 0 || pos[0] == 0 || pos[1] == 0 {
            return None;
        }
        let p_end = (1.0 / (introns.len() as f64 / genes.max(1) as f64).max(1.5)).clamp(0.01, 0.5);
        let p_init = (genes.max(1) as f64 / total as f64).clamp(1e-7, 1e-2);
        let prior = pos.map(|pk| {
            let r = (pk as f64 / total as f64).clamp(1e-7, 0.1);
            (r / (1.0 - r)).ln()
        });
        Some(Self {
            intron: Hist::fit(introns),
            exon: Hist::fit(exons),
            p_tr: [p_end.ln(), (1.0 - p_end).ln(), p_init.ln()],
            prior,
        })
    }

    fn to_vec(&self) -> Vec<f64> {
        let mut v = Vec::with_capacity(HMM_LEN);
        for h in [&self.intron, &self.exon] {
            v.extend([h.lo as f64, h.hi as f64]);
            v.extend(h.bins);
        }
        v.extend(self.p_tr);
        v.extend(self.prior);
        v
    }

    fn from_slice(s: &[f64]) -> Result<Self, String> {
        if s.len() != HMM_LEN {
            return Err("bad hmm".into());
        }
        let ph = |o: usize| -> Result<Hist, String> {
            let (lo, hi) = (s[o], s[o + 1]);
            if lo < 0.0 || hi < 0.0 || lo.fract() != 0.0 || hi.fract() != 0.0 {
                return Err("bad hist".into());
            }
            Ok(Hist::new(
                lo as usize,
                hi as usize,
                s[o + 2..o + 2 + BINS].try_into().unwrap(),
            ))
        };
        let o = 2 * (2 + BINS);
        Ok(Self {
            intron: ph(0)?,
            exon: ph(2 + BINS)?,
            p_tr: [s[o], s[o + 1], s[o + 2]],
            prior: [s[o + 3], s[o + 4]],
        })
    }

    fn decode(&self, evs: &mut [(usize, usize, f64)]) {
        let n = evs.len();
        if n == 0 {
            return;
        }
        let [lp_end, lp_cont, lp_init] = self.p_tr;
        let logits: Vec<f64> = evs
            .iter()
            .map(|&(_, k, p)| {
                let q = p.clamp(1e-7, 1.0 - 1e-7);
                (q / (1.0 - q)).ln() - self.prior[k]
            })
            .collect();
        let (mut idx, mut xs): ([Vec<usize>; 2], [Vec<usize>; 2]) = Default::default();
        for (i, &(x, k, _)) in evs.iter().enumerate() {
            idx[k].push(i);
            xs[k].push(x);
        }
        let win = |k: usize, lo: usize, hi: usize| -> &[usize] {
            let a = xs[k].partition_point(|&x| x < lo);
            let b = xs[k].partition_point(|&x| x <= hi);
            &idx[k][a..b]
        };

        let (mut ad, mut aa, mut ai) = (vec![NEG_INF; n], vec![NEG_INF; n], 0.0);
        for i in 0..n {
            let (xi, k, _) = evs[i];
            if k == 0 {
                let mut acc = ai + lp_init;
                if self.exon.lo <= self.exon.hi && xi >= self.exon.lo {
                    for &aj in win(1, xi.saturating_sub(self.exon.hi), xi - self.exon.lo) {
                        if aa[aj] > NEG_INF {
                            let ll = self.exon.eval(xi - evs[aj].0);
                            if ll > NEG_INF {
                                acc = lse(acc, aa[aj] + lp_cont + ll);
                            }
                        }
                    }
                }
                ad[i] = logits[i] + acc;
            } else if self.intron.lo <= self.intron.hi && xi >= self.intron.lo {
                let mut acc = NEG_INF;
                for &di in win(0, xi.saturating_sub(self.intron.hi), xi - self.intron.lo) {
                    if ad[di] > NEG_INF {
                        let ll = self.intron.eval(xi - evs[di].0);
                        if ll > NEG_INF {
                            acc = lse(acc, ad[di] + ll);
                        }
                    }
                }
                if acc > NEG_INF {
                    aa[i] = logits[i] + acc;
                    ai = lse(ai, aa[i] + lp_end);
                }
            }
        }

        let (mut bd, mut ba, mut bi) = (vec![NEG_INF; n], vec![NEG_INF; n], 0.0);
        for i in (0..n).rev() {
            let (xi, k, _) = evs[i];
            if k == 1 {
                let mut acc = bi + lp_end;
                if self.exon.lo <= self.exon.hi {
                    for &dk in win(
                        0,
                        xi.saturating_add(self.exon.lo),
                        xi.saturating_add(self.exon.hi),
                    ) {
                        if bd[dk] > NEG_INF {
                            let ll = self.exon.eval(evs[dk].0 - xi);
                            if ll > NEG_INF {
                                acc = lse(acc, lp_cont + ll + logits[dk] + bd[dk]);
                            }
                        }
                    }
                }
                ba[i] = acc;
            } else if self.intron.lo <= self.intron.hi {
                let mut acc = NEG_INF;
                for &aj in win(
                    1,
                    xi.saturating_add(self.intron.lo),
                    xi.saturating_add(self.intron.hi),
                ) {
                    if ba[aj] > NEG_INF {
                        let ll = self.intron.eval(evs[aj].0 - xi);
                        if ll > NEG_INF {
                            acc = lse(acc, ll + logits[aj] + ba[aj]);
                        }
                    }
                }
                bd[i] = acc;
                if acc > NEG_INF {
                    bi = lse(bi, lp_init + logits[i] + acc);
                }
            }
        }

        for i in 0..n {
            let lp = (if evs[i].1 == 0 {
                ad[i] + bd[i]
            } else {
                aa[i] + ba[i]
            }) - ai;
            evs[i].2 = if lp.is_finite() {
                lp.exp().clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
    }
}

#[derive(Clone)]
struct Params {
    w1: Array2<f64>,
    b1: Array1<f64>,
    blks: [(Array2<f64>, Array2<f64>, Array1<f64>); 4],
    w2: Array2<f64>,
    b2: Array1<f64>,
}

impl Params {
    fn zeros(dim: usize) -> Self {
        Self {
            w1: Array2::zeros((dim, H)),
            b1: Array1::zeros(H),
            blks: std::array::from_fn(|_| {
                (
                    Array2::zeros((K, H)),
                    Array2::zeros((H, H)),
                    Array1::zeros(H),
                )
            }),
            w2: Array2::zeros((H, 2)),
            b2: Array1::zeros(2),
        }
    }

    fn views(&self) -> Vec<&[f64]> {
        let mut v = vec![self.w1.as_slice().unwrap(), self.b1.as_slice().unwrap()];
        for (dw, pw, pb) in &self.blks {
            v.extend([
                dw.as_slice().unwrap(),
                pw.as_slice().unwrap(),
                pb.as_slice().unwrap(),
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
        for (dw, pw, pb) in &mut self.blks {
            v.push((dw.as_slice_mut().unwrap(), true));
            v.push((pw.as_slice_mut().unwrap(), true));
            v.push((pb.as_slice_mut().unwrap(), false));
        }
        v.push((self.w2.as_slice_mut().unwrap(), true));
        v.push((self.b2.as_slice_mut().unwrap(), false));
        v
    }
}

pub struct Model {
    config: WaveletConfig,
    p: Params,
    hmm: Option<Hmm>,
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
    let z = (*s ^ (*s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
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
    ext: &WaveletExtractor,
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
    ext: &WaveletExtractor,
    buf: &mut Vec<f64>,
) -> Array2<f64> {
    let n = num_site_positions(seq.len());
    let lo = start.saturating_sub(HALO);
    let elen = (start + len + HALO).min(n) - lo;
    let mut h =
        (extract_oriented(seq, lo, elen, strand, ext, None, buf).dot(&p.w1) + &p.b1).mapv(gelu);
    for ((dw, pw, pb), &dil) in p.blks.iter().zip(&DIL) {
        h += &(apply_dw(&h, dw, dil).dot(pw) + pb).mapv(gelu);
    }
    let c0 = if strand == Strand::Plus {
        start - lo
    } else {
        elen - (start - lo + len)
    };
    h.slice(s![c0..c0 + len, ..]).dot(&p.w2) + &p.b2
}

fn score_strand(
    p: &Params,
    hmm: Option<&Hmm>,
    seq: &PackedSeq,
    strand: Strand,
    ext: &WaveletExtractor,
) -> Vec<(usize, usize, f64)> {
    let n = num_site_positions(seq.len());
    let cut = if hmm.is_some() { MIN_CAND } else { 0.01 };
    let mut evs: Vec<(usize, usize, f64)> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map_init(Vec::<f64>::new, |buf, ci| {
            let (start, len) = (ci * CHUNK, (n - ci * CHUNK).min(CHUNK));
            let logits = forward_chunk(p, seq, start, len, strand, ext, buf);
            let mut out = Vec::new();
            for r in 0..len {
                let (row, pos) = (
                    if strand == Strand::Plus {
                        r
                    } else {
                        len - 1 - r
                    },
                    start + r,
                );
                let x = if strand == Strand::Plus {
                    pos
                } else {
                    n - 1 - pos
                };
                for k in 0..2 {
                    let prob = sigmoid(logits[(row, k)]);
                    if prob >= cut {
                        out.push((x, k, prob));
                    }
                }
            }
            out
        })
        .reduce(Vec::new, |mut a, b| {
            a.extend(b);
            a
        });
    if let Some(h) = hmm {
        evs.sort_unstable_by_key(|&(x, k, _)| (x, 1 - k));
        h.decode(&mut evs);
    }
    evs
}

fn chunk_grad(
    p: &Params,
    c: &TrainingContig<'_>,
    (ci, start, len): (usize, usize, usize),
    ext: &WaveletExtractor,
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
    for ((dw, pw, pb), &dil) in p.blks.iter().zip(&DIL) {
        let u = apply_dw(hs.last().unwrap(), dw, dil);
        let pre = u.dot(pw) + pb;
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
        g.blks[bi].1 = us[bi].t().dot(&d_pre);
        g.blks[bi].2 = d_pre.sum_axis(Axis(0));
        let d_u = d_pre.dot(&p.blks[bi].1.t());
        let (h_in, dus, fs) = (
            hs[bi].as_slice().unwrap(),
            d_u.as_slice().unwrap(),
            p.blks[bi].0.as_slice().unwrap(),
        );
        let (ddw, dhs) = (
            g.blks[bi].0.as_slice_mut().unwrap(),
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
            tp += usize::from(pairs[i].1);
            fp += usize::from(!pairs[i].1);
            i += 1;
        }
        let f1 = (2 * tp) as f64 / (total_pos + tp + fp) as f64;
        if tp > 0 && f1 > best_f1 {
            (best_f1, best_t) = (f1, 0.5 * (v + pairs.get(i).map_or(0.0, |x| x.0)));
        }
    }
    best_t
}

impl Model {
    pub fn wavelet_config(&self) -> &WaveletConfig {
        &self.config
    }

    pub fn predict_strand(
        &self,
        seqid: &str,
        seq: &PackedSeq,
        strand: Strand,
        ext: &WaveletExtractor,
    ) -> Vec<PredictedSpliceSite> {
        let n = num_site_positions(seq.len());
        let kinds = [SpliceSiteKind::Donor, SpliceSiteKind::Acceptor];
        let mut out: Vec<_> = score_strand(&self.p, self.hmm.as_ref(), seq, strand, ext)
            .into_iter()
            .filter(|&(_, k, score)| score >= self.thresholds[k])
            .map(|(x, k, score)| PredictedSpliceSite {
                seqid: seqid.to_owned(),
                pos: if strand == Strand::Plus { x } else { n - 1 - x },
                strand,
                kind: kinds[k],
                score,
            })
            .collect();
        out.sort_unstable_by_key(|s| (s.pos, s.kind));
        out
    }

    pub fn train(contigs: &[TrainingContig<'_>], ext: &WaveletExtractor) -> Self {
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
        for (dw, pw, _) in &mut p.blks {
            dw.mapv_inplace(|_| rng_normal(&mut seed) * (0.25 / K as f64).sqrt());
            dw.row_mut(R as usize).mapv_inplace(|v| v + 0.5);
            pw.mapv_inplace(|_| rng_normal(&mut seed) * (0.25 / H as f64).sqrt());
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
                    let cos = (std::f64::consts::PI
                        * (step as f64 / total_steps.max(1) as f64).min(1.0))
                    .cos();
                    let lr = (LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + cos))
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
        let hmm = if degen[0] || degen[1] {
            None
        } else {
            let mut introns: Vec<_> = contigs
                .iter()
                .flat_map(|c| c.labels.introns.iter().copied())
                .collect();
            let mut exons: Vec<_> = contigs
                .iter()
                .flat_map(|c| c.labels.exons.iter().copied())
                .collect();
            Hmm::fit(
                &mut introns,
                &mut exons,
                contigs.iter().map(|c| c.labels.genes).sum(),
                total,
                pos,
            )
        };
        let mut cands = contigs
            .par_iter()
            .enumerate()
            .map(|(ci, c)| {
                let n = num_site_positions(c.seq.len());
                let mut acc = [Vec::new(), Vec::new()];
                for (x, k, score) in score_strand(&p, hmm.as_ref(), c.seq, c.strand, ext) {
                    if !degen[k] && score >= 0.01 {
                        acc[k].push((
                            score,
                            masks[k][ci][if c.strand == Strand::Plus {
                                x
                            } else {
                                n - 1 - x
                            }],
                        ));
                    }
                }
                acc
            })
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
        Self {
            config: ext.config().clone(),
            p,
            hmm,
            thresholds,
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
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
        let flat: Vec<f64> = self.p.views().into_iter().flatten().copied().collect();
        let hstr = self
            .hmm
            .as_ref()
            .map_or_else(|| "none".into(), |h| jf(&h.to_vec()));
        with_writer(path, |w, l| {
            for s in [
                MAGIC.into(),
                ju(&self.config.scales),
                ju(&self.config.cycles),
                jf(&self.thresholds),
                hstr,
                jf(&flat),
            ] {
                writeln!(w, "{s}").map_err(|e| format!("{l}: {e}"))?;
            }
            Ok(())
        })
    }

    pub fn load(path: &Path) -> Result<Self, String> {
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
            let hl = next()?;
            let hmm = if hl.trim() == "none" {
                None
            } else {
                Some(
                    Hmm::from_slice(&hl.split(',').map(pf).collect::<Result<Vec<_>, _>>()?)
                        .map_err(|e| format!("{l}: {e}"))?,
                )
            };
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
            Ok(Self {
                config: cfg,
                p,
                hmm,
                thresholds: th,
            })
        })
    }
}
