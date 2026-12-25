use crate::seq::Strand;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SpliceSiteKind {
    Donor,
    Acceptor,
}

impl SpliceSiteKind {
    #[inline]
    pub const fn as_gff3_type(self) -> &'static str {
        match self {
            Self::Donor => "five_prime_cis_splice_site",
            Self::Acceptor => "three_prime_cis_splice_site",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PredictedSpliceSite {
    pub seqid: String,
    pub pos: usize,
    pub strand: Strand,
    pub kind: SpliceSiteKind,
    pub score: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlusStrandLabels {
    pub donors: Vec<usize>,
    pub acceptors: Vec<usize>,
}

#[inline]
pub const fn num_site_positions(seq_len: usize) -> usize {
    seq_len.saturating_sub(1)
}
