use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use crate::io::with_reader;
use crate::seq::Strand;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SiteLabels {
    pub donors: Vec<usize>,
    pub acceptors: Vec<usize>,
}

fn parent_ids(attrs: &str) -> Vec<&str> {
    attrs
        .split(';')
        .find_map(|item| {
            let (k, v) = item.trim().split_once('=')?;
            (k.trim() == "Parent").then(|| {
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect()
            })
        })
        .unwrap_or_default()
}

pub fn read_splice_sites_from<R: BufRead + ?Sized>(
    reader: &mut R,
    source: &str,
) -> Result<HashMap<(String, Strand), SiteLabels>, String> {
    let mut txs = HashMap::new();
    let (mut line, mut line_no) = (String::new(), 0usize);
    while reader
        .read_line(&mut line)
        .map_err(|e| format!("{source}: {e}"))?
        > 0
    {
        line_no += 1;
        let t = line.trim();
        if t.starts_with("##FASTA") {
            break;
        }
        if !t.is_empty() && !t.starts_with('#') {
            let cols: Vec<&str> = t.split('\t').collect();
            let strand = (cols.len() == 9 && cols[2] == "exon").then(|| match cols[6] {
                "+" => Some(Strand::Plus),
                "-" => Some(Strand::Minus),
                _ => None,
            });
            if let Some(Some(strand)) = strand {
                let start = cols[3]
                    .parse::<usize>()
                    .map_err(|_| format!("{source}:{line_no}: invalid start"))?;
                let end = cols[4]
                    .parse::<usize>()
                    .map_err(|_| format!("{source}:{line_no}: invalid end"))?;
                if start >= 1 && start <= end {
                    for parent in parent_ids(cols[8]) {
                        txs.entry((parent.to_owned(), strand))
                            .or_insert_with(|| (cols[0].to_owned(), Vec::new()))
                            .1
                            .push((start, end));
                    }
                }
            }
        }
        line.clear();
    }
    let mut out: HashMap<(String, Strand), SiteLabels> = HashMap::new();
    for ((_, strand), (seqid, mut exons)) in txs {
        if exons.len() < 2 {
            continue;
        }
        exons.sort_unstable();
        let entry = out.entry((seqid, strand)).or_default();
        for w in exons.windows(2) {
            let ((_, a_end), (b_start, _)) = (w[0], w[1]);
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
    for labels in out.values_mut() {
        labels.donors.sort_unstable();
        labels.donors.dedup();
        labels.acceptors.sort_unstable();
        labels.acceptors.dedup();
    }
    Ok(out)
}

pub fn read_splice_sites(path: &Path) -> Result<HashMap<(String, Strand), SiteLabels>, String> {
    with_reader(path, |r, label| read_splice_sites_from(r, label))
}
