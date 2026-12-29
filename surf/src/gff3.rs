use std::collections::{HashMap, HashSet};
use std::io::BufRead;
use std::path::Path;

use crate::io::with_reader;
use crate::seq::Strand;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SiteLabels {
    pub donors: Vec<usize>,
    pub acceptors: Vec<usize>,
    pub introns: Vec<usize>,
    pub exons: Vec<usize>,
    pub genes: usize,
}

fn attr_values<'a>(attrs: &'a str, key: &str) -> Vec<&'a str> {
    attrs
        .split(';')
        .find_map(|item| {
            let (k, v) = item.trim().split_once('=')?;
            (k.trim() == key).then(|| {
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect()
            })
        })
        .unwrap_or_default()
}

fn merge_spans(mut spans: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (s, e) in spans {
        if let Some(last) = merged.last_mut()
            && s <= last.1 + 1
        {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }
    merged
}

pub fn read_splice_sites_from<R: BufRead + ?Sized>(
    reader: &mut R,
    source: &str,
) -> Result<HashMap<(String, Strand), SiteLabels>, String> {
    let mut skip = HashSet::new();
    let mut txs: HashMap<(String, String, Strand), Vec<(usize, usize)>> = HashMap::new();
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
            if cols.len() == 9 {
                if matches!(cols[2], "gene" | "pseudogene") {
                    skip.extend(attr_values(cols[8], "ID").into_iter().map(str::to_owned));
                } else if cols[2] == "exon"
                    && let Some(strand) = match cols[6] {
                        "+" => Some(Strand::Plus),
                        "-" => Some(Strand::Minus),
                        _ => None,
                    }
                {
                    let start = cols[3]
                        .parse::<usize>()
                        .map_err(|_| format!("{source}:{line_no}: invalid start"))?;
                    let end = cols[4]
                        .parse::<usize>()
                        .map_err(|_| format!("{source}:{line_no}: invalid end"))?;
                    if start >= 1 && start <= end {
                        for parent in attr_values(cols[8], "Parent") {
                            txs.entry((cols[0].to_owned(), parent.to_owned(), strand))
                                .or_default()
                                .push((start, end));
                        }
                    }
                }
            }
        }
        line.clear();
    }
    let mut out: HashMap<(String, Strand), SiteLabels> = HashMap::new();
    for ((seqid, parent, strand), raw) in txs {
        if skip.contains(&parent) || raw.len() < 2 {
            continue;
        }
        let merged = merge_spans(raw);
        let pairs: Vec<_> = merged
            .windows(2)
            .filter(|w| w[1].0 >= w[0].1 + 3)
            .map(|w| (w[0].1, w[1].0))
            .collect();
        if pairs.is_empty() {
            continue;
        }
        let entry = out.entry((seqid, strand)).or_default();
        entry.genes += 1;
        for (a_end, b_start) in pairs {
            let (d, a) = match strand {
                Strand::Plus => (a_end, b_start - 3),
                Strand::Minus => (b_start - 3, a_end),
            };
            entry.donors.push(d);
            entry.acceptors.push(a);
            if b_start > a_end + 3 {
                entry.introns.push(b_start - 3 - a_end);
            }
        }
        for &(s, e) in &merged[1..merged.len() - 1] {
            entry.exons.push(e + 3 - s);
        }
    }
    for labels in out.values_mut() {
        labels.donors.sort_unstable();
        labels.donors.dedup();
        labels.acceptors.sort_unstable();
        labels.acceptors.dedup();
        labels.introns.sort_unstable();
        labels.exons.sort_unstable();
    }
    Ok(out)
}

pub fn read_splice_sites(path: &Path) -> Result<HashMap<(String, Strand), SiteLabels>, String> {
    with_reader(path, |r, label| read_splice_sites_from(r, label))
}
