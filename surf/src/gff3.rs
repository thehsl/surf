use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;

use crate::io::{TextReader, TextWriter};
use crate::site::{PlusStrandLabels, PredictedSpliceSite};

fn parse_parent_ids(attrs: &str) -> Vec<&str> {
    for item in attrs.split(';') {
        let item = item.trim();
        if let Some((k, v)) = item.split_once('=')
            && k.trim() == "Parent"
        {
            return v
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
        }
    }
    Vec::new()
}

pub fn read_plus_splice_sites_from<R: BufRead + ?Sized>(
    reader: &mut R,
    source: &str,
) -> Result<HashMap<String, PlusStrandLabels>, String> {
    let mut txs: HashMap<String, (String, Vec<(usize, usize)>)> = HashMap::new();
    let mut line = String::new();
    let mut line_no = 0usize;
    while reader
        .read_line(&mut line)
        .map_err(|e| format!("{source}: {e}"))?
        > 0
    {
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.starts_with("##FASTA") {
            break;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            line.clear();
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() != 9 || cols[2] != "CDS" || cols[6] != "+" {
            line.clear();
            continue;
        }
        let start = cols[3]
            .parse::<usize>()
            .map_err(|_| format!("{source}:{line_no}: invalid start coordinate"))?;
        let end = cols[4]
            .parse::<usize>()
            .map_err(|_| format!("{source}:{line_no}: invalid end coordinate"))?;
        if start < 1 || start > end {
            line.clear();
            continue;
        }
        for parent in parse_parent_ids(cols[8]) {
            let entry = txs
                .entry(parent.to_owned())
                .or_insert_with(|| (cols[0].to_owned(), Vec::new()));
            entry.1.push((start, end));
        }
        line.clear();
    }

    let mut by_contig: HashMap<String, PlusStrandLabels> = HashMap::new();
    for (seqid, mut cds) in txs.into_values() {
        if cds.len() < 2 {
            continue;
        }
        cds.sort_unstable();
        let entry = by_contig.entry(seqid).or_default();
        for pair in cds.windows(2) {
            let (_, a_end) = pair[0];
            let (b_start, _) = pair[1];
            if b_start >= a_end + 3 {
                entry.donors.push(a_end);
                entry.acceptors.push(b_start - 3);
            }
        }
    }
    for labels in by_contig.values_mut() {
        labels.donors.sort_unstable();
        labels.donors.dedup();
        labels.acceptors.sort_unstable();
        labels.acceptors.dedup();
    }
    Ok(by_contig)
}

pub fn read_plus_splice_sites(path: &Path) -> Result<HashMap<String, PlusStrandLabels>, String> {
    let label = path.display().to_string();
    let mut reader = TextReader::open(path).map_err(|e| format!("{label}: {e}"))?;
    let sites = read_plus_splice_sites_from(reader.reader(), &label)?;
    reader.finish().map_err(|e| format!("{label}: {e}"))?;
    Ok(sites)
}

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
