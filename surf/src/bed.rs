use std::io::Write;
use std::path::Path;

use crate::io::TextWriter;
use crate::site::PredictedSpliceSite;

pub fn write_bed_to<W: Write + ?Sized>(
    writer: &mut W,
    sites: &[PredictedSpliceSite],
    label: &str,
) -> Result<(), String> {
    for site in sites {
        let start = site.pos;
        let end = site.pos + 2;
        let name = site.kind.as_bed_name();
        let score = if site.score.is_finite() {
            format!("{:.6}", site.score)
        } else {
            ".".to_owned()
        };
        let strand = site.strand.as_str();
        writeln!(
            writer,
            "{}\t{start}\t{end}\t{name}\t{score}\t{strand}",
            site.seqid
        )
        .map_err(|e| format!("{label}: {e}"))?;
    }
    Ok(())
}

pub fn write_bed(out_path: &Path, sites: &[PredictedSpliceSite]) -> Result<(), String> {
    TextWriter::with_writer(out_path, |w, label| write_bed_to(w, sites, label))
}
