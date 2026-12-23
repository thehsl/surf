use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use rayon::prelude::*;

use crate::io::TextReader;
use crate::seq::{Strand, orient_interval};

pub type Span = (i64, i64);

pub struct OrientedTx<'a> {
    pub seqid: &'a str,
    pub strand: Strand,
    pub span: Span,
    pub introns: Vec<Span>,
}

#[derive(Clone, Debug)]
pub struct Transcript {
    pub seqid: String,
    pub strand: String,
    pub gid: String,
    pub tid: String,
    pub span: Span,
    pub introns: Vec<Span>,
}

impl Transcript {
    #[inline]
    pub fn strand_enum(&self) -> Option<Strand> {
        Strand::parse(&self.strand)
    }

    pub fn orient(&self, seq_len: i64) -> Option<OrientedTx<'_>> {
        let strand = self.strand_enum()?;
        let span = orient_interval(self.span.0, self.span.1, strand, seq_len);
        if span.1 < span.0 {
            return None;
        }
        let mut introns: Vec<Span> = self
            .introns
            .iter()
            .map(|&(start, end)| orient_interval(start, end, strand, seq_len))
            .filter(|&(start, end)| start > span.0 && end < span.1 && end >= start + 3)
            .collect();
        introns.sort_unstable();
        Some(OrientedTx {
            seqid: &self.seqid,
            strand,
            span,
            introns,
        })
    }
}

pub fn merge(spans: &[Span]) -> Vec<Span> {
    if spans.is_empty() {
        return Vec::new();
    }
    let mut ordered = spans.to_vec();
    ordered.sort_unstable();
    let mut merged = vec![ordered[0]];
    for &(start, end) in &ordered[1..] {
        let last = merged.last_mut().unwrap();
        if start <= last.1 + 1 {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    merged
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    if !bytes.contains(&b'%') {
        return input.to_owned();
    }
    let (mut out, mut idx) = (Vec::with_capacity(bytes.len()), 0);
    while idx < bytes.len() {
        if bytes[idx] == b'%'
            && idx + 2 < bytes.len()
            && let (Some(high), Some(low)) = (
                (bytes[idx + 1] as char).to_digit(16),
                (bytes[idx + 2] as char).to_digit(16),
            )
        {
            out.push(((high << 4) | low) as u8);
            idx += 3;
        } else {
            out.push(bytes[idx]);
            idx += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn parse_attributes(text: &str) -> HashMap<String, String> {
    let mut attrs = HashMap::new();
    for item in text.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let Some((key, value)) = item.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let normalized = if key.ends_with("ID")
            && key.len() > 2
            && key[..key.len() - 2].bytes().all(|b| b.is_ascii_digit())
        {
            "ID"
        } else {
            key
        };
        attrs.insert(normalized.to_owned(), percent_decode(value.trim()));
    }
    attrs
}

#[derive(Default)]
struct RawTx {
    seqid: String,
    strand: String,
    gid: String,
    tid: String,
    tx_span: Option<Span>,
    exon: Vec<Span>,
    cds: Vec<Span>,
    intron: Vec<Span>,
}

pub fn parse_gff3_from<R: BufRead + ?Sized>(
    reader: &mut R,
    source: &str,
) -> Result<Vec<Transcript>, String> {
    type Meta = (String, String, String, Option<Span>);
    let (mut meta, mut tx_index): (HashMap<String, Meta>, HashMap<String, usize>) =
        Default::default();
    let (mut raw_txs, mut children) = (Vec::new(), Vec::new());

    let (mut line, mut line_no) = (String::new(), 0usize);
    while reader
        .read_line(&mut line)
        .map_err(|e| format!("{source}: {e}"))?
        > 0
    {
        line_no += 1;
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        let parse_line = || {
            if trimmed.is_empty() || trimmed.starts_with('#') {
                return None;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            if cols.len() != 9 {
                println!("{source}:{line_no}: malformed GFF3 line");
                return None;
            }
            let (Ok(start), Ok(end)) = (cols[3].parse::<i64>(), cols[4].parse::<i64>()) else {
                println!("{source}:{line_no}: malformed coordinates");
                return None;
            };
            if start > end {
                println!("{source}:{line_no}: start exceeds end");
                return None;
            }
            Some((
                cols[0],
                cols[2],
                cols[6],
                (start, end),
                parse_attributes(cols[8]),
            ))
        };
        if let Some((seqid, feature, strand, interval, attrs)) = parse_line() {
            let get_attr = |key| attrs.get(key).filter(|val| !val.is_empty());
            match feature {
                "gene" => {
                    if let Some(gid) = get_attr("ID").or_else(|| get_attr("Name")) {
                        meta.insert(
                            gid.clone(),
                            (seqid.into(), strand.into(), gid.clone(), None),
                        );
                    }
                }
                "mRNA" | "transcript" => {
                    if let Some(tid) = get_attr("ID") {
                        let gid = get_attr("Parent").unwrap_or(tid);
                        let raw_tx = RawTx {
                            seqid: seqid.into(),
                            strand: strand.into(),
                            gid: gid.clone(),
                            tid: tid.clone(),
                            tx_span: Some(interval),
                            ..Default::default()
                        };
                        if let Some(&idx) = tx_index.get(tid) {
                            raw_txs[idx] = raw_tx;
                        } else {
                            tx_index.insert(tid.clone(), raw_txs.len());
                            raw_txs.push(raw_tx);
                        }
                        meta.entry(gid.clone())
                            .or_insert_with(|| (seqid.into(), strand.into(), gid.clone(), None));
                    } else {
                        println!("{source}:{line_no}: transcript without ID");
                    }
                }
                "exon" | "CDS" | "intron" => {
                    if let Some(parent) = get_attr("Parent") {
                        children.push((
                            parent.clone(),
                            feature.as_bytes()[0],
                            seqid.to_owned(),
                            strand.to_owned(),
                            interval,
                        ));
                    } else {
                        println!("{source}:{line_no}: {feature} without Parent");
                    }
                }
                _ => {
                    if let Some(id) = get_attr("ID") {
                        let gid = get_attr("Parent")
                            .and_then(|val| val.split(',').next())
                            .filter(|val| !val.is_empty())
                            .unwrap_or(id);
                        meta.insert(
                            id.clone(),
                            (seqid.into(), strand.into(), gid.into(), Some(interval)),
                        );
                    }
                }
            }
        }
        line.clear();
    }

    for (parents, kind, seqid, strand, interval) in children {
        for parent_id in parents.split(',') {
            let idx = *tx_index.entry(parent_id.to_owned()).or_insert_with(|| {
                let (meta_seqid, meta_strand, meta_gid, meta_span) = meta
                    .get(parent_id)
                    .cloned()
                    .unwrap_or_else(|| (seqid.clone(), strand.clone(), parent_id.to_owned(), None));
                raw_txs.push(RawTx {
                    seqid: meta_seqid,
                    strand: meta_strand,
                    gid: meta_gid,
                    tid: parent_id.to_owned(),
                    tx_span: meta_span,
                    ..Default::default()
                });
                raw_txs.len() - 1
            });
            match kind {
                b'e' => raw_txs[idx].exon.push(interval),
                b'C' => raw_txs[idx].cds.push(interval),
                _ => raw_txs[idx].intron.push(interval),
            }
        }
    }

    let gaps_to_introns = |merged_spans: &[Span]| -> Vec<Span> {
        merged_spans
            .windows(2)
            .filter_map(|pair| {
                (pair[1].0 > pair[0].1 + 1).then_some((pair[0].1 + 1, pair[1].0 - 1))
            })
            .collect()
    };
    Ok(raw_txs
        .into_par_iter()
        .filter_map(|raw_tx| {
            let (exon, cds, intron) = (
                merge(&raw_tx.exon),
                merge(&raw_tx.cds),
                merge(&raw_tx.intron),
            );
            let mut span = if !exon.is_empty() {
                (exon[0].0, exon.last().unwrap().1)
            } else if !cds.is_empty() {
                (cds[0].0, cds.last().unwrap().1)
            } else if let Some(tx_span) = raw_tx.tx_span {
                tx_span
            } else if !intron.is_empty() {
                (intron[0].0 - 1, intron.last().unwrap().1 + 1)
            } else {
                return None;
            };
            if let (Some(&(first_start, _)), Some(&(_, last_end))) = (intron.first(), intron.last())
            {
                span = (span.0.min(first_start - 1), span.1.max(last_end + 1));
            }
            let introns = if !intron.is_empty() {
                intron
            } else if !exon.is_empty() {
                gaps_to_introns(&exon)
            } else {
                gaps_to_introns(&cds)
            };
            Some(Transcript {
                seqid: raw_tx.seqid,
                strand: raw_tx.strand,
                gid: raw_tx.gid,
                tid: raw_tx.tid,
                span,
                introns,
            })
        })
        .collect())
}

pub fn parse_gff3(path: &Path) -> Result<Vec<Transcript>, String> {
    let label = path.display().to_string();
    let mut reader = TextReader::open(path).map_err(|e| format!("{label}: {e}"))?;
    let transcripts = parse_gff3_from(reader.reader(), &label)?;
    reader.finish().map_err(|e| format!("{label}: {e}"))?;
    Ok(transcripts)
}
