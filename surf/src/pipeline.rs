use std::path::Path;

use crate::annotate::SpliceTrainer;
use crate::gff3::write_gff3;
use crate::seq::{Genome, PackedSeq, Strand, read_fasta};
use crate::site::{PredictedSpliceSite, SpliceSiteKind, num_site_positions};
use crate::wavelet::FeatureExtractor;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineSummary {
    pub contigs: usize,
    pub total_bp: usize,
    pub scanned_sites: usize,
    pub window: usize,
    pub dim: usize,
    pub predicted_donors: usize,
    pub predicted_acceptors: usize,
}

pub struct SplicePipeline<'a> {
    extractor: &'a dyn FeatureExtractor,
    trainer: &'a dyn SpliceTrainer,
}

impl<'a> SplicePipeline<'a> {
    pub fn new(extractor: &'a dyn FeatureExtractor, trainer: &'a dyn SpliceTrainer) -> Self {
        Self { extractor, trainer }
    }

    pub fn run_genome(&self, genome: &Genome) -> (Vec<PredictedSpliceSite>, PipelineSummary) {
        let mut seqids: Vec<&String> = genome.keys().collect();
        seqids.sort_unstable();
        let plus_contigs: Vec<(&str, &PackedSeq)> = seqids
            .iter()
            .map(|id| (id.as_str(), &genome[*id]))
            .collect();
        let model = self.trainer.fit(&plus_contigs, self.extractor);
        let mut total_bp = 0usize;
        let mut scanned_sites = 0usize;
        let mut sites = Vec::new();
        for &(seqid, seq) in &plus_contigs {
            total_bp += seq.len();
            scanned_sites += num_site_positions(seq.len()) * 2;
            sites.extend(model.predict_strand(seqid, seq, Strand::Plus, self.extractor));
            sites.extend(model.predict_strand(seqid, seq, Strand::Minus, self.extractor));
        }
        let mut predicted_donors = 0usize;
        let mut predicted_acceptors = 0usize;
        for site in &sites {
            match site.kind {
                SpliceSiteKind::Donor => predicted_donors += 1,
                SpliceSiteKind::Acceptor => predicted_acceptors += 1,
            }
        }
        let cfg = self.extractor.config();
        let summary = PipelineSummary {
            contigs: plus_contigs.len(),
            total_bp,
            scanned_sites,
            window: cfg.max_window(),
            dim: self.extractor.dim(),
            predicted_donors,
            predicted_acceptors,
        };
        (sites, summary)
    }

    pub fn run_files(&self, fasta: &Path, out_gff3: &Path) -> Result<PipelineSummary, String> {
        let genome = read_fasta(fasta)?;
        let (sites, summary) = self.run_genome(&genome);
        write_gff3(out_gff3, "surf", &sites)?;
        Ok(summary)
    }
}
