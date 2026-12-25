use crate::annotate::CoarseAnnotation;
use crate::seq::{PackedSeq, Strand};

pub type Span = (i64, i64);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PredictedGene {
    pub seqid: String,
    pub strand: Strand,
    pub cds: Vec<Span>,
}

pub trait AnnotationRestorer: Sync {
    fn restore(&self, seq: &PackedSeq, coarse: &CoarseAnnotation) -> Vec<PredictedGene>;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PlaceholderRestorer;

impl AnnotationRestorer for PlaceholderRestorer {
    fn restore(&self, _seq: &PackedSeq, _coarse: &CoarseAnnotation) -> Vec<PredictedGene> {
        Vec::new()
    }
}
