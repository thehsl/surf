use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::AddAssign;

use rayon::prelude::*;

use crate::gff3::{SpliceSites, Tx};
use crate::seq::Strand;

#[derive(Clone, Copy, Default)]
pub struct MetricRow {
    pub tp: usize,
    pub fp: usize,
    pub fn_: usize,
}

impl MetricRow {
    fn ratio(num: usize, den: usize) -> f64 {
        if den == 0 {
            0.0
        } else {
            num as f64 / den as f64
        }
    }

    pub fn precision(self) -> f64 {
        Self::ratio(self.tp, self.tp + self.fp)
    }

    pub fn recall(self) -> f64 {
        Self::ratio(self.tp, self.tp + self.fn_)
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

fn tally(truth: &HashSet<i64>, pred: &[i64]) -> MetricRow {
    let ps: HashSet<i64> = pred.iter().copied().collect();
    let tp = ps.iter().filter(|x| truth.contains(*x)).count();
    MetricRow {
        tp,
        fp: ps.len() - tp,
        fn_: truth.len() - tp,
    }
}

pub fn evaluate_splicing(truth: &[&Tx], pred: &[SpliceSites<'_>]) -> EvalReport {
    let by_tid: HashMap<&str, &SpliceSites<'_>> =
        pred.iter().map(|p| (p.tx.tid.as_str(), p)).collect();
    let mut rep = truth
        .par_iter()
        .fold(EvalReport::default, |mut acc, tr| {
            let Some(&p) = by_tid.get(tr.tid.as_str()) else {
                return acc;
            };
            acc.n_genes += 1;
            let (mut td, mut ta) = (HashSet::new(), HashSet::new());
            for (s, e) in tr.introns() {
                if e >= s {
                    let (d, a) = if tr.strand == Strand::Plus {
                        (s, e)
                    } else {
                        (e, s)
                    };
                    td.insert(d);
                    ta.insert(a);
                }
            }
            acc.ss5 += tally(&td, &p.donors);
            acc.ss3 += tally(&ta, &p.acceptors);
            acc
        })
        .reduce(EvalReport::default, |mut a, b| {
            a.n_genes += b.n_genes;
            a.ss5 += b.ss5;
            a.ss3 += b.ss3;
            a
        });
    rep.ss_all = MetricRow {
        tp: rep.ss5.tp + rep.ss3.tp,
        fp: rep.ss5.fp + rep.ss3.fp,
        fn_: rep.ss5.fn_ + rep.ss3.fn_,
    };
    rep
}
