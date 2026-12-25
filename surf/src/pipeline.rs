use std::path::Path;

use crate::annotate::CompressedAnnotator;
use crate::gff3::write_gff3;
use crate::restore::{AnnotationRestorer, PredictedGene};
use crate::seq::{Genome, read_fasta};
use crate::wavelet::GenomeCompressor;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineSummary {
    pub contigs: usize,
    pub total_bp: usize,
    pub total_frames: usize,
    pub window: usize,
    pub hop: usize,
    pub dim: usize,
    pub genes: usize,
}

pub struct AnnotationPipeline<'a> {
    compressor: &'a dyn GenomeCompressor,
    annotator: &'a dyn CompressedAnnotator,
    restorer: &'a dyn AnnotationRestorer,
}

impl<'a> AnnotationPipeline<'a> {
    pub fn new(
        compressor: &'a dyn GenomeCompressor,
        annotator: &'a dyn CompressedAnnotator,
        restorer: &'a dyn AnnotationRestorer,
    ) -> Self {
        Self {
            compressor,
            annotator,
            restorer,
        }
    }

    pub fn run_genome(&self, genome: &Genome) -> (Vec<PredictedGene>, PipelineSummary) {
        let mut seqids: Vec<&String> = genome.keys().collect();
        seqids.sort_unstable();
        let cfg = self.compressor.config();
        let mut total_bp = 0usize;
        let mut total_frames = 0usize;
        let mut genes = Vec::new();
        for seqid in &seqids {
            let seq = &genome[*seqid];
            total_bp += seq.len();
            let compressed = self.compressor.compress_contig(seqid, seq, false);
            total_frames += compressed.num_frames();
            let coarse = self.annotator.annotate(&compressed);
            genes.extend(self.restorer.restore(seq, &coarse));
        }
        let summary = PipelineSummary {
            contigs: seqids.len(),
            total_bp,
            total_frames,
            window: cfg.max_window(),
            hop: cfg.hop,
            dim: self.compressor.dim(),
            genes: genes.len(),
        };
        (genes, summary)
    }

    pub fn run_files(&self, fasta: &Path, out_gff3: &Path) -> Result<PipelineSummary, String> {
        let genome = read_fasta(fasta)?;
        let (genes, summary) = self.run_genome(&genome);
        write_gff3(out_gff3, "surf", &genes)?;
        Ok(summary)
    }
}
