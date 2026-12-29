use std::io::Write;
use std::path::Path;

use crate::io::with_writer;
use crate::seq::Strand;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SpliceSiteKind {
    Donor,
    Acceptor,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PredictedSpliceSite {
    pub seqid: String,
    pub pos: usize,
    pub strand: Strand,
    pub kind: SpliceSiteKind,
    pub score: f64,
}

pub fn write_bed_to<W: Write + ?Sized>(
    writer: &mut W,
    sites: &[PredictedSpliceSite],
    label: &str,
) -> Result<(), String> {
    for s in sites {
        let name = if s.kind == SpliceSiteKind::Donor {
            "donor"
        } else {
            "acceptor"
        };
        let strand = if s.strand == Strand::Plus { "+" } else { "-" };
        let score = if s.score.is_finite() {
            format!("{:.6}", s.score)
        } else {
            ".".into()
        };
        writeln!(
            writer,
            "{}\t{}\t{}\t{name}\t{score}\t{strand}",
            s.seqid,
            s.pos,
            s.pos + 2
        )
        .map_err(|e| format!("{label}: {e}"))?;
    }
    Ok(())
}

pub fn write_bed(out_path: &Path, sites: &[PredictedSpliceSite]) -> Result<(), String> {
    with_writer(out_path, |w, label| write_bed_to(w, sites, label))
}
