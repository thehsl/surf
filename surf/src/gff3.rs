use std::io::Write;
use std::path::Path;

use crate::io::TextWriter;
use crate::site::PredictedSpliceSite;

pub fn write_gff3_to<W: Write + ?Sized>(
    writer: &mut W,
    source: &str,
    sites: &[PredictedSpliceSite],
    label: &str,
) -> Result<(), String> {
    writeln!(writer, "##gff-version 3").map_err(|e| format!("{label}: {e}"))?;
    for (idx, site) in sites.iter().enumerate() {
        let start = site.pos + 1;
        let end = site.pos + 2;
        let feature = site.kind.as_gff3_type();
        let st = site.strand.as_str();
        let score = if site.score.is_finite() {
            format!("{:.6}", site.score)
        } else {
            ".".to_owned()
        };
        writeln!(
            writer,
            "{}\t{source}\t{feature}\t{start}\t{end}\t{score}\t{st}\t.\tID=ss{}",
            site.seqid,
            idx + 1
        )
        .map_err(|e| format!("{label}: {e}"))?;
    }
    Ok(())
}

pub fn write_gff3(
    out_path: &Path,
    source: &str,
    sites: &[PredictedSpliceSite],
) -> Result<(), String> {
    let label = out_path.display().to_string();
    let mut writer = TextWriter::create(out_path).map_err(|e| format!("{label}: {e}"))?;
    write_gff3_to(writer.writer(), source, sites, &label)?;
    writer.finish().map_err(|e| format!("{label}: {e}"))
}
