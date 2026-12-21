use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;

use crate::io::{TextReader, TextWriter};
use crate::seq::{Strand, to_tx_interval};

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

    pub fn orient(&self, tx_len: i64) -> Option<OrientedTx<'_>> {
        let strand = self.strand_enum()?;
        let sc = strand.code();
        let span = to_tx_interval(self.span.0, self.span.1 - self.span.0 + 1, sc, tx_len);
        if span.1 < span.0 {
            return None;
        }
        let mut introns: Vec<Span> = self
            .introns
            .iter()
            .map(|&(a, b)| to_tx_interval(a, b - a + 1, sc, tx_len))
            .filter(|&(a, b)| a > span.0 && b < span.1 && b >= a + 3)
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

struct RawTranscript {
    seqid: String,
    strand: String,
    gid: String,
    tid: String,
    tx_span: Option<Span>,
    exon: Vec<Span>,
    cds: Vec<Span>,
    intron: Vec<Span>,
}

fn exons_to_introns(spans: &[Span]) -> Vec<Span> {
    spans
        .windows(2)
        .filter_map(|w| {
            let iv = (w[0].1 + 1, w[1].0 - 1);
            (iv.1 >= iv.0).then_some(iv)
        })
        .collect()
}

pub fn parse_gff3_from<R: BufRead + ?Sized>(
    reader: &mut R,
    source: &str,
) -> Result<Vec<Transcript>, String> {
    let mut genes: HashMap<String, (String, String)> = HashMap::new();
    let mut tx_idx: HashMap<String, usize> = HashMap::new();
    let mut raw_txs: Vec<RawTranscript> = Vec::new();
    let mut children: Vec<(Vec<String>, String, String, String, i64, i64)> = Vec::new();

    let (mut line, mut lno) = (String::new(), 0usize);
    loop {
        line.clear();
        if reader
            .read_line(&mut line)
            .map_err(|e| format!("{source}: read error: {e}"))?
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
            println!("{source}:{lno}: malformed GFF3 line");
            continue;
        }
        let (seqid, feat, strand) = (cols[0], cols[2], cols[6]);
        let (Ok(start), Ok(end)) = (cols[3].parse::<i64>(), cols[4].parse::<i64>()) else {
            println!("{source}:{lno}: malformed coordinates");
            continue;
        };
        if start > end {
            println!("{source}:{lno}: start exceeds end");
            continue;
        }
        let attrs = parse_attributes(cols[8]);

        if feat == "gene" {
            if let Some(gid) = attrs
                .get("ID")
                .or_else(|| attrs.get("Name"))
                .filter(|v| !v.is_empty())
            {
                genes.insert(gid.clone(), (seqid.to_owned(), strand.to_owned()));
            }
        } else if matches!(feat, "mRNA" | "transcript") {
            let Some(tid) = attrs.get("ID").filter(|v| !v.is_empty()) else {
                println!("{source}:{lno}: transcript without ID");
                continue;
            };
            let gid = attrs.get("Parent").filter(|v| !v.is_empty()).unwrap_or(tid);
            let tr = RawTranscript {
                seqid: seqid.to_owned(),
                strand: strand.to_owned(),
                gid: gid.clone(),
                tid: tid.clone(),
                tx_span: Some((start, end)),
                exon: Vec::new(),
                cds: Vec::new(),
                intron: Vec::new(),
            };
            if let Some(&idx) = tx_idx.get(tid) {
                raw_txs[idx] = tr;
            } else {
                tx_idx.insert(tid.clone(), raw_txs.len());
                raw_txs.push(tr);
            }
            genes
                .entry(gid.clone())
                .or_insert_with(|| (seqid.to_owned(), strand.to_owned()));
        } else if matches!(feat, "exon" | "CDS" | "intron") {
            let Some(parent) = attrs.get("Parent").filter(|v| !v.is_empty()) else {
                println!("{source}:{lno}: {feat} without Parent");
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

    for (parents, feat, seqid, strand, start, end) in children {
        for p in parents {
            let idx = *tx_idx.entry(p.clone()).or_insert_with(|| {
                let g = genes
                    .entry(p.clone())
                    .or_insert_with(|| (seqid.clone(), strand.clone()))
                    .clone();
                raw_txs.push(RawTranscript {
                    seqid: g.0,
                    strand: g.1,
                    gid: p.clone(),
                    tid: p,
                    tx_span: None,
                    exon: Vec::new(),
                    cds: Vec::new(),
                    intron: Vec::new(),
                });
                raw_txs.len() - 1
            });
            match feat.as_str() {
                "exon" => raw_txs[idx].exon.push((start, end)),
                "CDS" => raw_txs[idx].cds.push((start, end)),
                "intron" => raw_txs[idx].intron.push((start, end)),
                _ => {}
            }
        }
    }

    Ok(raw_txs
        .into_iter()
        .filter_map(|raw| {
            let exon = merge(&raw.exon);
            let cds = merge(&raw.cds);
            let intron = merge(&raw.intron);
            let span = if !exon.is_empty() {
                (exon[0].0, exon.last().unwrap().1)
            } else if !cds.is_empty() {
                (cds[0].0, cds.last().unwrap().1)
            } else if let Some((mut lo, mut hi)) = raw.tx_span {
                if let Some(&(ilo, _)) = intron.first() {
                    lo = lo.min(ilo - 1);
                }
                if let Some(&(_, ihi)) = intron.last() {
                    hi = hi.max(ihi + 1);
                }
                (lo, hi)
            } else if !intron.is_empty() {
                (intron[0].0 - 1, intron.last().unwrap().1 + 1)
            } else {
                return None;
            };
            let introns = if !intron.is_empty() {
                intron
            } else if !exon.is_empty() {
                exons_to_introns(&exon)
            } else {
                exons_to_introns(&cds)
            };
            Some(Transcript {
                seqid: raw.seqid,
                strand: raw.strand,
                gid: raw.gid,
                tid: raw.tid,
                span,
                introns,
            })
        })
        .collect())
}

pub fn parse_gff3(path: &Path) -> Result<Vec<Transcript>, String> {
    let label = path.display().to_string();
    let mut reader =
        TextReader::open(path).map_err(|e| format!("{label}: failed to open GFF3: {e}"))?;
    let txs = parse_gff3_from(reader.reader(), &label)?;
    reader
        .finish()
        .map_err(|e| format!("{label}: reader error: {e}"))?;
    Ok(txs)
}

#[derive(Clone, Debug)]
pub struct GffRecord {
    pub seqid: String,
    pub feature: &'static str,
    pub start: i64,
    pub end: i64,
    pub strand: String,
    pub id: String,
    pub parent: Option<String>,
}

pub fn build_output_records(transcripts: &[Transcript]) -> Vec<GffRecord> {
    let mut records = Vec::new();
    for tr in transcripts {
        records.push(GffRecord {
            seqid: tr.seqid.clone(),
            feature: "transcript",
            start: tr.span.0,
            end: tr.span.1,
            strand: tr.strand.clone(),
            id: tr.tid.clone(),
            parent: None,
        });
        for (i, &(s, e)) in tr.introns.iter().enumerate() {
            records.push(GffRecord {
                seqid: tr.seqid.clone(),
                feature: "intron",
                start: s,
                end: e,
                strand: tr.strand.clone(),
                id: format!("{}.intron.{}", tr.tid, i + 1),
                parent: Some(tr.tid.clone()),
            });
        }
    }
    records.sort_by(|a, b| {
        let ord = |f: &str| u8::from(f != "transcript");
        (&a.seqid, a.start, a.end, ord(a.feature), &a.strand, &a.id).cmp(&(
            &b.seqid,
            b.start,
            b.end,
            ord(b.feature),
            &b.strand,
            &b.id,
        ))
    });
    records
}

pub fn write_gff3_to<W: Write + ?Sized>(
    writer: &mut W,
    records: &[GffRecord],
    sequence_regions: &[(String, usize)],
    source: &str,
) -> Result<(), String> {
    let err = |e: std::io::Error| format!("{source}: write error: {e}");
    writeln!(writer, "##gff-version 3").map_err(err)?;
    for (seqid, length) in sequence_regions {
        writeln!(writer, "##sequence-region {seqid} 1 {length}").map_err(err)?;
    }
    for r in records {
        match &r.parent {
            Some(p) => writeln!(
                writer,
                "{}\tsurfboard\t{}\t{}\t{}\t.\t{}\t.\tID={};Parent={p}",
                r.seqid, r.feature, r.start, r.end, r.strand, r.id
            ),
            None => writeln!(
                writer,
                "{}\tsurfboard\t{}\t{}\t{}\t.\t{}\t.\tID={}",
                r.seqid, r.feature, r.start, r.end, r.strand, r.id
            ),
        }
        .map_err(err)?;
    }
    Ok(())
}

pub fn write_gff3(
    path: &Path,
    records: &[GffRecord],
    sequence_regions: &[(String, usize)],
) -> Result<(), String> {
    let label = path.display().to_string();
    let mut writer =
        TextWriter::create(path).map_err(|e| format!("{label}: failed to create GFF3: {e}"))?;
    write_gff3_to(writer.writer(), records, sequence_regions, &label)?;
    writer
        .finish()
        .map_err(|e| format!("{label}: writer close error: {e}"))
}
