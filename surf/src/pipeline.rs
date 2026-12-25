use std::collections::HashMap;
use std::path::Path;

use crate::annotate::{ModelStore, SpliceModel, SpliceTrainer, TrainingContig};
use crate::gff3::{read_plus_splice_sites, write_gff3};
use crate::seq::{Genome, PackedSeq, Strand, read_fasta};
use crate::site::{PlusStrandLabels, PredictedSpliceSite, SpliceSiteKind, num_site_positions};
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
    pub plus_donors: usize,
    pub plus_acceptors: usize,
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
        labels: &HashMap<String, PlusStrandLabels>,
    ) -> (Box<dyn SpliceModel>, TrainSummary) {
        let (sorted, total_bp) = sorted_contigs(genome);
        let empty = PlusStrandLabels::default();
        let mut plus_donors = 0usize;
        let mut plus_acceptors = 0usize;
        let contigs: Vec<TrainingContig<'_>> = sorted
            .into_iter()
            .map(|(seqid, seq)| {
                let site_labels = labels.get(seqid).unwrap_or(&empty);
                plus_donors += site_labels.donors.len();
                plus_acceptors += site_labels.acceptors.len();
                TrainingContig {
                    seqid,
                    seq,
                    labels: site_labels,
                }
            })
            .collect();
        let model = self.trainer.train(&contigs, self.extractor);
        let summary = TrainSummary {
            contigs: contigs.len(),
            total_bp,
            plus_donors,
            plus_acceptors,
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
        let labels = read_plus_splice_sites(gff)?;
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
            sites.extend(
                self.model
                    .predict_strand(seqid, seq, Strand::Plus, self.extractor),
            );
            sites.extend(
                self.model
                    .predict_strand(seqid, seq, Strand::Minus, self.extractor),
            );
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

    pub fn run_files(&self, fasta: &Path, out_gff3: &Path) -> Result<PredictSummary, String> {
        let genome = read_fasta(fasta)?;
        let (sites, summary) = self.run_genome(&genome);
        write_gff3(out_gff3, "surf", &sites)?;
        Ok(summary)
    }
}
