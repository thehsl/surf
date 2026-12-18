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
    let mut out = vec![ordered[0]];
    for &(s, e) in &ordered[1..] {
        let last = out.last_mut().unwrap();
        if s <= last.1 + 1 {
            last.1 = last.1.max(e);
        } else {
            out.push((s, e));
        }
    }
    out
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
    let (mut out, mut i) = (Vec::with_capacity(bytes.len()), 0);
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn parse_attributes(text: &str) -> HashMap<String, String> {
    let mut attrs = HashMap::new();
    for item in text.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let Some((k_raw, v_raw)) = item.split_once('=') else {
            continue;
        };
        let k = k_raw.trim();
        let norm = if k != "ID"
            && k != "Parent"
            && k.ends_with("ID")
            && k.len() > 2
            && k[..k.len() - 2].bytes().all(|b| b.is_ascii_digit())
        {
            "ID"
        } else {
            k
        };
        attrs.insert(norm.to_owned(), percent_decode(v_raw.trim()));
    }
    attrs
}

pub fn parse_gff3(path: &Path) -> Result<Vec<Transcript>, String> {
    let mut reader = TextReader::open(path)
        .map_err(|e| format!("{}: failed to open GFF3: {e}", path.display()))?;
    let mut genes: HashMap<String, (String, String, i64, i64)> = HashMap::new();
    let mut tx_idx: HashMap<String, usize> = HashMap::new();
    let mut transcripts: Vec<Transcript> = Vec::new();
    let mut children: Vec<(Vec<String>, String, String, String, i64, i64)> = Vec::new();

    let (mut line, mut lno) = (String::new(), 0usize);
    loop {
        line.clear();
        if reader
            .read_line(&mut line)
            .map_err(|e| format!("{}: read error: {e}", path.display()))?
            == 0
        {
            break;
        }
        lno += 1;
        let s = line.trim_end_matches(&['\r', '\n'][..]);
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = s.split('\t').collect();
        if cols.len() != 9 {
            println!("{}:{lno}: malformed GFF3 line", path.display());
            continue;
        }
        let (seqid, feat, strand) = (cols[0], cols[2], cols[6]);
        let (Ok(start), Ok(end)) = (cols[3].parse::<i64>(), cols[4].parse::<i64>()) else {
            println!("{}:{lno}: malformed coordinates", path.display());
            continue;
        };
        if start > end {
            println!("{}:{lno}: start exceeds end", path.display());
            continue;
        }
        let attrs = parse_attributes(cols[8]);

        if feat == "gene" {
            if let Some(gid) = attrs
                .get("ID")
                .or_else(|| attrs.get("Name"))
                .filter(|v| !v.is_empty())
            {
                genes.insert(
                    gid.clone(),
                    (seqid.to_owned(), strand.to_owned(), start, end),
                );
            }
        } else if matches!(feat, "mRNA" | "transcript") {
            let Some(tid) = attrs.get("ID").filter(|v| !v.is_empty()) else {
                println!("{}:{lno}: transcript without ID", path.display());
                continue;
            };
            let gid = attrs.get("Parent").filter(|v| !v.is_empty()).unwrap_or(tid);
            let tr = Transcript::new(
                seqid.to_owned(),
                strand.to_owned(),
                gid.clone(),
                tid.clone(),
            );
            if let Some(&idx) = tx_idx.get(tid) {
                transcripts[idx] = tr;
            } else {
                tx_idx.insert(tid.clone(), transcripts.len());
                transcripts.push(tr);
            }
            genes
                .entry(gid.clone())
                .or_insert_with(|| (seqid.to_owned(), strand.to_owned(), start, end));
        } else if matches!(
            feat,
            "exon" | "CDS" | "five_prime_UTR" | "three_prime_UTR" | "start_codon" | "stop_codon"
        ) {
            let Some(parent) = attrs.get("Parent").filter(|v| !v.is_empty()) else {
                println!("{}:{lno}: {feat} without Parent", path.display());
                continue;
            };
            children.push((
                parent.split(',').map(str::to_owned).collect(),
                feat.to_owned(),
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

    for (parents, feat, seqid, strand, start, end) in children {
        for p in parents {
            let idx = *tx_idx.entry(p.clone()).or_insert_with(|| {
                let g = genes
                    .entry(p.clone())
                    .or_insert_with(|| (seqid.clone(), strand.clone(), start, end))
                    .clone();
                transcripts.push(Transcript::new(g.0, g.1, p.clone(), p));
                transcripts.len() - 1
            });
            transcripts[idx].push_span(&feat, (start, end));
        }
    }

    Ok(transcripts
        .into_iter()
        .filter_map(|mut tr| {
            tr.exon = merge(&tr.exon);
            tr.cds = merge(&tr.cds);
            tr.utr5 = merge(&tr.utr5);
            tr.utr3 = merge(&tr.utr3);
            tr.start_codon = merge(&tr.start_codon);
            tr.stop_codon = merge(&tr.stop_codon);
            if tr.exon.is_empty() && !tr.cds.is_empty() {
                tr.exon = tr.cds.clone();
            }
            (!tr.exon.is_empty() || !tr.cds.is_empty()).then_some(tr)
        })
        .collect())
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
    let err = |e: std::io::Error| format!("{}: write error: {e}", path.display());
    {
        let w = writer.writer();
        writeln!(w, "##gff-version 3").map_err(err)?;
        for (seqid, length) in sequence_regions {
            writeln!(w, "##sequence-region {seqid} 1 {length}").map_err(err)?;
        }
        for r in records {
            match &r.parent {
                Some(p) => writeln!(
                    w,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\tID={};Parent={p}",
                    r.seqid, r.source, r.feature, r.start, r.end, r.score, r.strand, r.phase, r.id
                ),
                None => writeln!(
                    w,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\tID={}",
                    r.seqid, r.source, r.feature, r.start, r.end, r.score, r.strand, r.phase, r.id
                ),
            }
            .map_err(err)?;
        }
    }
    writer
        .finish()
        .map_err(|e| format!("{}: writer close error: {e}", path.display()))
}
