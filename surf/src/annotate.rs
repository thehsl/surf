use crate::wavelet::CompressedSequence;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoarseAnnotation {
    pub seqid: String,
    pub bp_len: usize,
    pub window: usize,
    pub hop: usize,
    pub frame_count: usize,
}

pub trait CompressedAnnotator: Sync {
    fn annotate(&self, compressed: &CompressedSequence) -> CoarseAnnotation;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PlaceholderAnnotator;

impl CompressedAnnotator for PlaceholderAnnotator {
    fn annotate(&self, compressed: &CompressedSequence) -> CoarseAnnotation {
        CoarseAnnotation {
            seqid: compressed.seqid.clone(),
            bp_len: compressed.bp_len,
            window: compressed.window,
            hop: compressed.hop,
            frame_count: compressed.num_frames(),
        }
    }
}
