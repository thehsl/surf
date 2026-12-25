use crate::seq::{PackedSeq, Strand};
use crate::site::PredictedSpliceSite;
use crate::wavelet::FeatureExtractor;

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
    fn fit(
        &self,
        plus_contigs: &[(&str, &PackedSeq)],
        extractor: &dyn FeatureExtractor,
    ) -> Box<dyn SpliceModel>;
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
    fn fit(
        &self,
        _plus_contigs: &[(&str, &PackedSeq)],
        _extractor: &dyn FeatureExtractor,
    ) -> Box<dyn SpliceModel> {
        Box::new(PlaceholderModel)
    }
}
