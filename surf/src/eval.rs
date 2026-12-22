use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::AddAssign;

use rayon::prelude::*;

use crate::gff3::{Span, Transcript};
use crate::seq::Strand;

#[derive(Clone, Copy, Default)]
pub struct MetricRow {
    pub tp: usize,
    pub fp: usize,
    pub fn_: usize,
}

impl MetricRow {
    pub fn precision(self) -> f64 {
        let d = self.tp + self.fp;
        if d == 0 {
            0.0
        } else {
            self.tp as f64 / d as f64
        }
    }

    pub fn recall(self) -> f64 {
        let d = self.tp + self.fn_;
        if d == 0 {
            0.0
        } else {
            self.tp as f64 / d as f64
        }
    }

    pub fn f1(self) -> f64 {
        let (p, r) = (self.precision(), self.recall());
        if p + r == 0.0 {
            0.0
        } else {
            2.0 * p * r / (p + r)
        }
    }
}

impl AddAssign for MetricRow {
    fn add_assign(&mut self, rhs: Self) {
        self.tp += rhs.tp;
        self.fp += rhs.fp;
        self.fn_ += rhs.fn_;
    }
}

#[derive(Default)]
pub struct EvalReport {
    pub n_genes: usize,
    pub ss5: MetricRow,
    pub ss3: MetricRow,
    pub ss_all: MetricRow,
    pub intron: MetricRow,
    pub chain: MetricRow,
}

impl fmt::Display for EvalReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "genes: {}", self.n_genes)?;
        write!(
            f,
            "{:<14} {:<10} {:<10} {:<10} {:<8} {:<8} {:<8}",
            "metric", "F1", "precision", "recall", "TP", "FP", "FN"
        )?;
        for (name, m) in [
            ("5ss", self.ss5),
            ("3ss", self.ss3),
            ("all-ss", self.ss_all),
            ("intron", self.intron),
            ("intron-chain", self.chain),
        ] {
            write!(
                f,
                "\n{:<14} {:>6.2}%    {:>6.2}%    {:>6.2}%    {:<8} {:<8} {:<8}",
                name,
                m.f1() * 100.0,
                m.precision() * 100.0,
                m.recall() * 100.0,
                m.tp,
                m.fp,
                m.fn_
            )?;
        }
        Ok(())
    }
}

fn tally<T: Eq + std::hash::Hash>(truth: &HashSet<T>, pred: &HashSet<T>) -> MetricRow {
    let tp = pred.iter().filter(|x| truth.contains(*x)).count();
    MetricRow {
        tp,
        fp: pred.len() - tp,
        fn_: truth.len() - tp,
    }
}

fn tx_parts(tr: &Transcript) -> (HashSet<i64>, HashSet<i64>, HashSet<Span>, Vec<Span>) {
    let mut ivs = tr.introns.clone();
    ivs.sort_unstable();
    let plus = tr.strand_enum() == Some(Strand::Plus);
    let (mut d, mut a, mut i) = (HashSet::new(), HashSet::new(), HashSet::new());
    for &iv in &ivs {
        if iv.1 >= iv.0 {
            i.insert(iv);
            let (dp, ap) = if plus { iv } else { (iv.1, iv.0) };
            d.insert(dp);
            a.insert(ap);
        }
    }
    (d, a, i, ivs)
}

pub fn evaluate_splicing(truth: &[Transcript], pred: &[Transcript]) -> EvalReport {
    let by_tid: HashMap<&str, &Transcript> = pred.iter().map(|t| (t.tid.as_str(), t)).collect();
    let mut rep = truth
        .par_iter()
        .fold(EvalReport::default, |mut acc, t| {
            let Some(&p) = by_tid.get(t.tid.as_str()) else {
                return acc;
            };
            acc.n_genes += 1;
            let ((td, ta, ti, tc), (pd, pa, pi, pc)) = (tx_parts(t), tx_parts(p));
            acc.ss5 += tally(&td, &pd);
            acc.ss3 += tally(&ta, &pa);
            acc.intron += tally(&ti, &pi);
            if !tc.is_empty() || !pc.is_empty() {
                if tc == pc {
                    acc.chain.tp += 1;
                } else {
                    acc.chain.fp += usize::from(!pc.is_empty());
                    acc.chain.fn_ += usize::from(!tc.is_empty());
                }
            }
            acc
        })
        .reduce(EvalReport::default, |mut a, b| {
            a.n_genes += b.n_genes;
            a.ss5 += b.ss5;
            a.ss3 += b.ss3;
            a.intron += b.intron;
            a.chain += b.chain;
            a
        });
    rep.ss_all = MetricRow {
        tp: rep.ss5.tp + rep.ss3.tp,
        fp: rep.ss5.fp + rep.ss3.fp,
        fn_: rep.ss5.fn_ + rep.ss3.fn_,
    };
    rep
}
