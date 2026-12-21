use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

use rayon::prelude::*;

use crate::gff3::Transcript;
use crate::io::TextWriter;

pub fn write_bed_to<W: Write + ?Sized>(
    writer: &mut W,
    transcripts: &[Transcript],
    source: &str,
) -> Result<(), String> {
    let err = |e: std::io::Error| format!("{source}: write error: {e}");
    let mut rows: Vec<(&str, i64, i64, &str)> = transcripts
        .par_iter()
        .flat_map_iter(|tr| {
            let chrom = tr.seqid.as_str();
            let gid = tr.gid.as_str();
            tr.introns.iter().filter_map(move |&(is, ie)| {
                (is >= 1 && ie >= is).then_some((chrom, is - 1, ie, gid))
            })
        })
        .collect();
    rows.par_sort_unstable();
    rows.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1 && a.2 == b.2);

    let mut counts: HashMap<(&str, &str), usize> = HashMap::new();
    for (chrom, start, end, gid) in rows {
        let idx = counts.entry((chrom, gid)).or_insert(0);
        *idx += 1;
        writeln!(writer, "{chrom}\t{start}\t{end}\t{gid}.intron{idx}").map_err(err)?;
    }
    Ok(())
}

pub fn write_bed(path: &Path, transcripts: &[Transcript]) -> Result<(), String> {
    let label = path.display().to_string();
    let mut writer =
        TextWriter::create(path).map_err(|e| format!("{label}: failed to create BED: {e}"))?;
    write_bed_to(writer.writer(), transcripts, &label)?;
    writer
        .finish()
        .map_err(|e| format!("{label}: writer close error: {e}"))
}
