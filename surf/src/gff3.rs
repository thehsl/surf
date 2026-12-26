use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use crate::io::TextReader;
use crate::seq::Strand;
use crate::site::SiteLabels;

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

pub fn read_splice_sites_from<R: BufRead + ?Sized>(
    reader: &mut R,
    source: &str,
) -> Result<HashMap<(String, Strand), SiteLabels>, String> {
    let mut txs = HashMap::new();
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
        let strand = if cols.len() == 9 && cols[2] == "CDS" {
            match cols[6] {
                "+" => Some(Strand::Plus),
                "-" => Some(Strand::Minus),
                _ => None,
            }
        } else {
            None
        };
        let Some(strand) = strand else {
            line.clear();
            continue;
        };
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
                .entry((parent.to_owned(), strand))
                .or_insert_with(|| (cols[0].to_owned(), Vec::new()));
            entry.1.push((start, end));
        }
        line.clear();
    }

    let mut by_contig: HashMap<(String, Strand), SiteLabels> = HashMap::new();
    for ((_, strand), (seqid, mut cds)) in txs {
        if cds.len() < 2 {
            continue;
        }
        cds.sort_unstable();
        let entry = by_contig.entry((seqid, strand)).or_default();
        for pair in cds.windows(2) {
            let (_, a_end) = pair[0];
            let (b_start, _) = pair[1];
            if b_start >= a_end + 3 {
                let (d, a) = match strand {
                    Strand::Plus => (a_end, b_start - 3),
                    Strand::Minus => (b_start - 3, a_end),
                };
                entry.donors.push(d);
                entry.acceptors.push(a);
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

pub fn read_splice_sites(path: &Path) -> Result<HashMap<(String, Strand), SiteLabels>, String> {
    TextReader::with_reader(path, |r, label| read_splice_sites_from(r, label))
}
