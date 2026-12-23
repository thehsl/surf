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
        let denom = self.tp + self.fp;
        if denom == 0 {
            0.0
        } else {
            self.tp as f64 / denom as f64
        }
    }

    pub fn recall(self) -> f64 {
        let denom = self.tp + self.fn_;
        if denom == 0 {
            0.0
        } else {
            self.tp as f64 / denom as f64
        }
    }

    pub fn f1(self) -> f64 {
        let (prec, rec) = (self.precision(), self.recall());
        if prec + rec == 0.0 {
            0.0
        } else {
            2.0 * prec * rec / (prec + rec)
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

fn transcript_splice_parts(
    tr: &Transcript,
) -> (HashSet<i64>, HashSet<i64>, HashSet<Span>, Vec<Span>) {
    let mut sorted_introns = tr.introns.clone();
    sorted_introns.sort_unstable();
    let is_plus = tr.strand_enum() == Some(Strand::Plus);
    let (mut donors, mut acceptors, mut introns) = (HashSet::new(), HashSet::new(), HashSet::new());
    for &interval in &sorted_introns {
        if interval.1 >= interval.0 {
            introns.insert(interval);
            let (donor_pos, acceptor_pos) = if is_plus {
                interval
            } else {
                (interval.1, interval.0)
            };
            donors.insert(donor_pos);
            acceptors.insert(acceptor_pos);
        }
    }
    (donors, acceptors, introns, sorted_introns)
}

pub fn evaluate_splicing(truth: &[Transcript], pred: &[Transcript]) -> EvalReport {
    let pred_by_tid: HashMap<&str, &Transcript> =
        pred.iter().map(|tr| (tr.tid.as_str(), tr)).collect();
    let mut report = truth
        .par_iter()
        .fold(EvalReport::default, |mut acc, truth_tx| {
            let Some(&pred_tx) = pred_by_tid.get(truth_tx.tid.as_str()) else {
                return acc;
            };
            acc.n_genes += 1;
            let (
                (truth_donors, truth_acceptors, truth_introns, truth_chain),
                (pred_donors, pred_acceptors, pred_introns, pred_chain),
            ) = (
                transcript_splice_parts(truth_tx),
                transcript_splice_parts(pred_tx),
            );
            acc.ss5 += tally(&truth_donors, &pred_donors);
            acc.ss3 += tally(&truth_acceptors, &pred_acceptors);
            acc.intron += tally(&truth_introns, &pred_introns);
            if !truth_chain.is_empty() || !pred_chain.is_empty() {
                if truth_chain == pred_chain {
                    acc.chain.tp += 1;
                } else {
                    acc.chain.fp += usize::from(!pred_chain.is_empty());
                    acc.chain.fn_ += usize::from(!truth_chain.is_empty());
                }
            }
            acc
        })
        .reduce(EvalReport::default, |mut acc, part| {
            acc.n_genes += part.n_genes;
            acc.ss5 += part.ss5;
            acc.ss3 += part.ss3;
            acc.intron += part.intron;
            acc.chain += part.chain;
            acc
        });
    report.ss_all = MetricRow {
        tp: report.ss5.tp + report.ss3.tp,
        fp: report.ss5.fp + report.ss3.fp,
        fn_: report.ss5.fn_ + report.ss3.fn_,
    };
    report
}
