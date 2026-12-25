use std::fs;
use std::path::Path;

use crate::seq::{PackedSeq, Strand};
use crate::site::{PlusStrandLabels, PredictedSpliceSite};
use crate::wavelet::FeatureExtractor;

const PLACEHOLDER_MAGIC: &str = "surf-model-placeholder-v0\n";

pub struct TrainingContig<'a> {
    pub seqid: &'a str,
    pub seq: &'a PackedSeq,
    pub labels: &'a PlusStrandLabels,
}

pub trait SpliceModel: Sync {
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
        plus_contigs: &[TrainingContig<'_>],
        extractor: &dyn FeatureExtractor,
    ) -> Box<dyn SpliceModel>;
}

pub trait ModelStore: Sync {
    fn save(&self, model: &dyn SpliceModel, path: &Path) -> Result<(), String>;
    fn load(&self, path: &Path) -> Result<Box<dyn SpliceModel>, String>;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PlaceholderModel;

impl SpliceModel for PlaceholderModel {
    fn predict_strand(
        &self,
        _seqid: &str,
        _seq: &PackedSeq,
        _strand: Strand,
        _extractor: &dyn FeatureExtractor,
    ) -> Vec<PredictedSpliceSite> {
        Vec::new()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PlaceholderTrainer;

impl SpliceTrainer for PlaceholderTrainer {
    fn train(
        &self,
        _plus_contigs: &[TrainingContig<'_>],
        _extractor: &dyn FeatureExtractor,
    ) -> Box<dyn SpliceModel> {
        Box::new(PlaceholderModel)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PlaceholderModelStore;

impl ModelStore for PlaceholderModelStore {
    fn save(&self, _model: &dyn SpliceModel, path: &Path) -> Result<(), String> {
        fs::write(path, PLACEHOLDER_MAGIC).map_err(|e| format!("{}: {e}", path.display()))
    }

    fn load(&self, path: &Path) -> Result<Box<dyn SpliceModel>, String> {
        let content = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if content != PLACEHOLDER_MAGIC {
            return Err(format!("{}: invalid model format", path.display()));
        }
        Ok(Box::new(PlaceholderModel))
    }
}
