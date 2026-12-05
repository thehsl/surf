use std::collections::HashMap;
use std::path::Path;

use crate::seq::{TextReader, TextWriter};

pub type Span = (i64, i64);

#[derive(Clone, Debug)]
pub struct Transcript {
    pub seqid: String,
    pub strand: String,
    pub gid: String,
    pub tid: String,
    pub exon: Vec<Span>,
    pub cds: Vec<Span>,
    pub utr5: Vec<Span>,
    pub utr3: Vec<Span>,
    pub start_codon: Vec<Span>,
    pub stop_codon: Vec<Span>,
}

impl Transcript {
    pub fn new(seqid: String, strand: String, gid: String, tid: String) -> Self {
        Self {
            seqid,
            strand,
            gid,
            tid,
            exon: Vec::new(),
            cds: Vec::new(),
            utr5: Vec::new(),
            utr3: Vec::new(),
            start_codon: Vec::new(),
            stop_codon: Vec::new(),
        }
    }

    pub fn push_span(&mut self, feature: &str, span: Span) {
        match feature {
            "exon" => self.exon.push(span),
            "CDS" => self.cds.push(span),
            "five_prime_UTR" => self.utr5.push(span),
            "three_prime_UTR" => self.utr3.push(span),
            "start_codon" => self.start_codon.push(span),
            "stop_codon" => self.stop_codon.push(span),
            _ => {}
        }
    }
}

pub fn merge(spans: &[Span]) -> Vec<Span> {
    if spans.is_empty() {
        return Vec::new();
    }
    let mut ordered = spans.to_vec();
    ordered.sort_unstable();
    let mut merged: Vec<Span> = Vec::with_capacity(ordered.len());
    merged.push(ordered[0]);
    for &(start, end) in &ordered[1..] {
        let last = merged.last_mut().unwrap();
        if start <= last.1 + 1 {
            if end > last.1 {
                last.1 = end;
            }
        } else {
            merged.push((start, end));
        }
    }
    merged
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    if !bytes.contains(&b'%') {
        return input.to_owned();
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn parse_attributes(text: &str) -> HashMap<String, String> {
    let mut attributes = HashMap::new();
    for item in text.split(';') {
        let item = item.trim();
        if item.is_empty() {
            continue;
        }
        let Some((key_raw, value_raw)) = item.split_once('=') else {
            continue;
        };
        let key = key_raw.trim();
        let norm_key = if key != "ID"
            && key != "Parent"
            && key.ends_with("ID")
            && key.len() > 2
            && key[..key.len() - 2].bytes().all(|b| b.is_ascii_digit())
        {
            "ID"
        } else {
            key
        };
        attributes.insert(norm_key.to_owned(), percent_decode(value_raw.trim()));
    }
    attributes
}

fn is_transcript_type(feature: &str) -> bool {
    matches!(feature, "mRNA" | "transcript")
}

fn is_child_type(feature: &str) -> bool {
    matches!(
        feature,
        "exon" | "CDS" | "five_prime_UTR" | "three_prime_UTR" | "start_codon" | "stop_codon"
    )
}

pub fn parse_gff3(path: &Path) -> Result<Vec<Transcript>, String> {
    let mut reader = TextReader::open(path)
        .map_err(|e| format!("{}: failed to open GFF3: {e}", path.display()))?;
    let mut genes: HashMap<String, (String, String, i64, i64)> = HashMap::new();
    let mut transcript_index: HashMap<String, usize> = HashMap::new();
    let mut transcripts: Vec<Transcript> = Vec::new();
    let mut children: Vec<(Vec<String>, String, String, String, i64, i64)> = Vec::new();

    let mut line = String::new();
    let mut line_number: usize = 0;
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("{}: read error: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        line_number += 1;
        let stripped = line.trim_end_matches(&['\r', '\n'][..]);
        if stripped.is_empty() || stripped.starts_with('#') {
            continue;
        }
        let mut iter = stripped.split('\t');
        let fields: [&str; 9] = match (
            iter.next(),
            iter.next(),
            iter.next(),
            iter.next(),
            iter.next(),
            iter.next(),
            iter.next(),
            iter.next(),
            iter.next(),
            iter.next(),
        ) {
            (
                Some(f0),
                Some(f1),
                Some(f2),
                Some(f3),
                Some(f4),
                Some(f5),
                Some(f6),
                Some(f7),
                Some(f8),
                None,
            ) => [f0, f1, f2, f3, f4, f5, f6, f7, f8],
            _ => {
                println!("{}:{}: malformed GFF3 line", path.display(), line_number);
                continue;
            }
        };
        let seqid = fields[0];
        let feature = fields[2];
        let (Ok(start), Ok(end)) = (fields[3].parse::<i64>(), fields[4].parse::<i64>()) else {
            println!("{}:{}: malformed coordinates", path.display(), line_number);
            continue;
        };
        if start > end {
            println!("{}:{}: start exceeds end", path.display(), line_number);
            continue;
        }
        let strand = fields[6];
        let attributes = parse_attributes(fields[8]);

        if feature == "gene" {
            let gid = attributes
                .get("ID")
                .filter(|s| !s.is_empty())
                .or_else(|| attributes.get("Name").filter(|s| !s.is_empty()));
            if let Some(gid) = gid {
                genes.insert(
                    gid.clone(),
                    (seqid.to_owned(), strand.to_owned(), start, end),
                );
            }
        } else if is_transcript_type(feature) {
            let tid = attributes.get("ID").filter(|s| !s.is_empty());
            let Some(tid) = tid else {
                println!("{}:{}: transcript without ID", path.display(), line_number);
                continue;
            };
            let gid = attributes
                .get("Parent")
                .filter(|s| !s.is_empty())
                .unwrap_or(tid);
            let tr = Transcript::new(
                seqid.to_owned(),
                strand.to_owned(),
                gid.clone(),
                tid.clone(),
            );
            if let Some(&idx) = transcript_index.get(tid) {
                transcripts[idx] = tr;
            } else {
                let idx = transcripts.len();
                transcript_index.insert(tid.clone(), idx);
                transcripts.push(tr);
            }
            genes
                .entry(gid.clone())
                .or_insert_with(|| (seqid.to_owned(), strand.to_owned(), start, end));
        } else if is_child_type(feature) {
            let parent = attributes.get("Parent").filter(|s| !s.is_empty());
            let Some(parent) = parent else {
                println!(
                    "{}:{}: {} without Parent",
                    path.display(),
                    line_number,
                    feature
                );
                continue;
            };
            let parents: Vec<String> = parent.split(',').map(|s| s.to_owned()).collect();
            children.push((
                parents,
                feature.to_owned(),
                seqid.to_owned(),
                strand.to_owned(),
                start,
                end,
            ));
        }
    }
    reader
        .finish()
        .map_err(|e| format!("{}: reader error: {e}", path.display()))?;

    for (parents, feature, seqid, strand, start, end) in children {
        for parent in parents {
            let idx = if let Some(&idx) = transcript_index.get(&parent) {
                idx
            } else {
                let gene = genes
                    .entry(parent.clone())
                    .or_insert_with(|| (seqid.clone(), strand.clone(), start, end))
                    .clone();
                let tr = Transcript::new(gene.0, gene.1, parent.clone(), parent.clone());
                let idx = transcripts.len();
                transcript_index.insert(parent, idx);
                transcripts.push(tr);
                idx
            };
            transcripts[idx].push_span(&feature, (start, end));
        }
    }

    let mut result = Vec::with_capacity(transcripts.len());
    for mut tr in transcripts {
        tr.exon = merge(&tr.exon);
        tr.cds = merge(&tr.cds);
        tr.utr5 = merge(&tr.utr5);
        tr.utr3 = merge(&tr.utr3);
        tr.start_codon = merge(&tr.start_codon);
        tr.stop_codon = merge(&tr.stop_codon);
        if tr.exon.is_empty() && !tr.cds.is_empty() {
            tr.exon = tr.cds.clone();
        }
        if !tr.exon.is_empty() || !tr.cds.is_empty() {
            result.push(tr);
        }
    }
    Ok(result)
}

#[derive(Clone, Debug)]
pub struct GffRecord {
    pub seqid: String,
    pub source: &'static str,
    pub feature: &'static str,
    pub start: i64,
    pub end: i64,
    pub score: &'static str,
    pub strand: String,
    pub phase: &'static str,
    pub id: String,
    pub parent: Option<String>,
}

pub fn write_gff3(
    path: &Path,
    records: &[GffRecord],
    sequence_regions: &[(String, usize)],
) -> Result<(), String> {
    let mut writer = TextWriter::create(path)
        .map_err(|e| format!("{}: failed to create GFF3: {e}", path.display()))?;
    {
        let w = writer.writer();
        writeln!(w, "##gff-version 3")
            .map_err(|e| format!("{}: write error: {e}", path.display()))?;
        for (seqid, length) in sequence_regions {
            writeln!(w, "##sequence-region {seqid} 1 {length}")
                .map_err(|e| format!("{}: write error: {e}", path.display()))?;
        }
        for rec in records {
            if let Some(parent) = &rec.parent {
                writeln!(
                    w,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\tID={};Parent={}",
                    rec.seqid,
                    rec.source,
                    rec.feature,
                    rec.start,
                    rec.end,
                    rec.score,
                    rec.strand,
                    rec.phase,
                    rec.id,
                    parent
                )
                .map_err(|e| format!("{}: write error: {e}", path.display()))?;
            } else {
                writeln!(
                    w,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\tID={}",
                    rec.seqid,
                    rec.source,
                    rec.feature,
                    rec.start,
                    rec.end,
                    rec.score,
                    rec.strand,
                    rec.phase,
                    rec.id
                )
                .map_err(|e| format!("{}: write error: {e}", path.display()))?;
            }
        }
    }
    writer
        .finish()
        .map_err(|e| format!("{}: writer close error: {e}", path.display()))?;
    Ok(())
}
