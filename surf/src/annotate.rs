use std::any::Any;
use std::path::Path;

use crate::bed::PredictedSpliceSite;
use crate::gff3::SiteLabels;
use crate::seq::{PackedSeq, Strand};
use crate::wavelet::{FeatureExtractor, WaveletConfig};

pub struct TrainingContig<'a> {
    pub seqid: &'a str,
    pub seq: &'a PackedSeq,
    pub strand: Strand,
    pub labels: &'a SiteLabels,
}

pub trait SpliceModel: Any + Sync {
    fn wavelet_config(&self) -> Option<&WaveletConfig>;
    fn predict_strand(
        &self,
        seqid: &str,
        seq: &PackedSeq,
        strand: Strand,
        extractor: &dyn FeatureExtractor,
    ) -> Vec<PredictedSpliceSite>;
}

pub trait SpliceTrainer: Sync {
    fn train(
        &self,
        contigs: &[TrainingContig<'_>],
        extractor: &dyn FeatureExtractor,
    ) -> Box<dyn SpliceModel>;
}

pub trait ModelStore: Sync {
    fn save(&self, model: &dyn SpliceModel, path: &Path) -> Result<(), String>;
    fn load(&self, path: &Path) -> Result<Box<dyn SpliceModel>, String>;
}
