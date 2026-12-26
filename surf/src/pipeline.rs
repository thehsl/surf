use std::collections::HashMap;
use std::path::Path;

use crate::annotate::{ModelStore, SpliceModel, SpliceTrainer, TrainingContig};
use crate::bed::write_bed;
use crate::gff3::read_splice_sites;
use crate::seq::{Genome, PackedSeq, Strand, read_fasta};
use crate::site::{PredictedSpliceSite, SiteLabels, SpliceSiteKind, num_site_positions};
use crate::wavelet::FeatureExtractor;

fn sorted_contigs(genome: &Genome) -> (Vec<(&str, &PackedSeq)>, usize) {
    let mut seqids: Vec<&String> = genome.keys().collect();
    seqids.sort_unstable();
    let mut total_bp = 0usize;
    let contigs = seqids
        .into_iter()
        .map(|seqid| {
            let seq = &genome[seqid];
            total_bp += seq.len();
            (seqid.as_str(), seq)
        })
        .collect();
    (contigs, total_bp)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainSummary {
    pub contigs: usize,
    pub total_bp: usize,
    pub donors: usize,
    pub acceptors: usize,
    pub window: usize,
    pub dim: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PredictSummary {
    pub contigs: usize,
    pub total_bp: usize,
    pub scanned_sites: usize,
    pub window: usize,
    pub dim: usize,
    pub predicted_donors: usize,
    pub predicted_acceptors: usize,
}

pub struct TrainPipeline<'a> {
    extractor: &'a dyn FeatureExtractor,
    trainer: &'a dyn SpliceTrainer,
    store: &'a dyn ModelStore,
}

impl<'a> TrainPipeline<'a> {
    pub fn new(
        extractor: &'a dyn FeatureExtractor,
        trainer: &'a dyn SpliceTrainer,
        store: &'a dyn ModelStore,
    ) -> Self {
        Self {
            extractor,
            trainer,
            store,
        }
    }

    pub fn run_genome(
        &self,
        genome: &Genome,
        labels: &HashMap<(String, Strand), SiteLabels>,
    ) -> (Box<dyn SpliceModel>, TrainSummary) {
        let (sorted, total_bp) = sorted_contigs(genome);
        let n_contigs = sorted.len();
        let empty = SiteLabels::default();
        let (mut donors, mut acceptors) = (0usize, 0usize);
        let mut contigs = Vec::with_capacity(n_contigs * 2);
        for (seqid, seq) in sorted {
            for strand in [Strand::Plus, Strand::Minus] {
                let site_labels = labels.get(&(seqid.to_owned(), strand)).unwrap_or(&empty);
                donors += site_labels.donors.len();
                acceptors += site_labels.acceptors.len();
                contigs.push(TrainingContig {
                    seqid,
                    seq,
                    strand,
                    labels: site_labels,
                });
            }
        }
        let model = self.trainer.train(&contigs, self.extractor);
        let summary = TrainSummary {
            contigs: n_contigs,
            total_bp,
            donors,
            acceptors,
            window: self.extractor.config().max_window(),
            dim: self.extractor.dim(),
        };
        (model, summary)
    }

    pub fn run_files(
        &self,
        fasta: &Path,
        gff: &Path,
        out_model: &Path,
    ) -> Result<TrainSummary, String> {
        let genome = read_fasta(fasta)?;
        let labels = read_splice_sites(gff)?;
        let (model, summary) = self.run_genome(&genome, &labels);
        self.store.save(model.as_ref(), out_model)?;
        Ok(summary)
    }
}

pub struct PredictPipeline<'a> {
    extractor: &'a dyn FeatureExtractor,
    model: &'a dyn SpliceModel,
}

impl<'a> PredictPipeline<'a> {
    pub fn new(extractor: &'a dyn FeatureExtractor, model: &'a dyn SpliceModel) -> Self {
        Self { extractor, model }
    }

    pub fn run_genome(&self, genome: &Genome) -> (Vec<PredictedSpliceSite>, PredictSummary) {
        let (sorted, total_bp) = sorted_contigs(genome);
        let n_contigs = sorted.len();
        let mut scanned_sites = 0usize;
        let mut sites = Vec::new();
        for (seqid, seq) in sorted {
            scanned_sites += num_site_positions(seq.len()) * 2;
            for strand in [Strand::Plus, Strand::Minus] {
                sites.extend(
                    self.model
                        .predict_strand(seqid, seq, strand, self.extractor),
                );
            }
        }
        let mut predicted_donors = 0usize;
        let mut predicted_acceptors = 0usize;
        for site in &sites {
            match site.kind {
                SpliceSiteKind::Donor => predicted_donors += 1,
                SpliceSiteKind::Acceptor => predicted_acceptors += 1,
            }
        }
        let summary = PredictSummary {
            contigs: n_contigs,
            total_bp,
            scanned_sites,
            window: self.extractor.config().max_window(),
            dim: self.extractor.dim(),
            predicted_donors,
            predicted_acceptors,
        };
        (sites, summary)
    }

    pub fn run_files(&self, fasta: &Path, out_bed: &Path) -> Result<PredictSummary, String> {
        let genome = read_fasta(fasta)?;
        let (sites, summary) = self.run_genome(&genome);
        write_bed(out_bed, &sites)?;
        Ok(summary)
    }
}
