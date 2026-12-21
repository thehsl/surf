use std::collections::{HashMap, HashSet};
use std::fmt;

use rayon::prelude::*;

use crate::gff3::{Span, Transcript};
use crate::seq::Strand;

type TxEvalParts = (HashSet<i64>, HashSet<i64>, HashSet<Span>, Vec<Span>);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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

    fn add_assign(&mut self, rhs: Self) {
        self.tp += rhs.tp;
        self.fp += rhs.fp;
        self.fn_ += rhs.fn_;
    }
}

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

fn tally_set<T: Eq + std::hash::Hash>(truth: &HashSet<T>, pred: &HashSet<T>) -> MetricRow {
    let tp = pred.iter().filter(|x| truth.contains(*x)).count();
    MetricRow {
        tp,
        fp: pred.len() - tp,
        fn_: truth.len() - tp,
    }
}

fn extract_tx_parts(tr: &Transcript) -> TxEvalParts {
    let mut ivs = tr.introns.clone();
    ivs.sort_unstable();
    let plus = tr.strand_enum() == Some(Strand::Plus);
    let (mut d_set, mut a_set, mut i_set) = (HashSet::new(), HashSet::new(), HashSet::new());
    for &iv in &ivs {
        if iv.1 >= iv.0 {
            i_set.insert(iv);
            if plus {
                d_set.insert(iv.0);
                a_set.insert(iv.1);
            } else {
                d_set.insert(iv.1);
                a_set.insert(iv.0);
            }
        }
    }
    (d_set, a_set, i_set, ivs)
}

pub fn evaluate_splicing(truth: &[Transcript], pred: &[Transcript]) -> EvalReport {
    let by_tid: HashMap<&str, &Transcript> = pred.iter().map(|t| (t.tid.as_str(), t)).collect();
    let (n_genes, ss5, ss3, intron, chain) = truth
        .par_iter()
        .fold(
            || {
                (
                    0usize,
                    MetricRow::default(),
                    MetricRow::default(),
                    MetricRow::default(),
                    MetricRow::default(),
                )
            },
            |(mut ng, mut s5, mut s3, mut intr, mut ch), t| {
                let Some(&p) = by_tid.get(t.tid.as_str()) else {
                    return (ng, s5, s3, intr, ch);
                };
                ng += 1;
                let (td, ta, ti, tc) = extract_tx_parts(t);
                let (pd, pa, pi, pc) = extract_tx_parts(p);
                s5.add_assign(tally_set(&td, &pd));
                s3.add_assign(tally_set(&ta, &pa));
                intr.add_assign(tally_set(&ti, &pi));
                if !tc.is_empty() || !pc.is_empty() {
                    if tc == pc {
                        ch.tp += 1;
                    } else {
                        if !pc.is_empty() {
                            ch.fp += 1;
                        }
                        if !tc.is_empty() {
                            ch.fn_ += 1;
                        }
                    }
                }
                (ng, s5, s3, intr, ch)
            },
        )
        .reduce(
            || {
                (
                    0usize,
                    MetricRow::default(),
                    MetricRow::default(),
                    MetricRow::default(),
                    MetricRow::default(),
                )
            },
            |(ng1, mut s5a, mut s3a, mut ia, mut ca), (ng2, s5b, s3b, ib, cb)| {
                s5a.add_assign(s5b);
                s3a.add_assign(s3b);
                ia.add_assign(ib);
                ca.add_assign(cb);
                (ng1 + ng2, s5a, s3a, ia, ca)
            },
        );

    let ss_all = MetricRow {
        tp: ss5.tp + ss3.tp,
        fp: ss5.fp + ss3.fp,
        fn_: ss5.fn_ + ss3.fn_,
    };
    EvalReport {
        n_genes,
        ss5,
        ss3,
        ss_all,
        intron,
        chain,
    }
}

pub fn format_eval_report(report: &EvalReport) -> String {
    report.to_string().trim_end().to_owned()
}
