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

    pub fn orient(&self, tx_len: i64) -> Option<OrientedTx<'_>> {
        let strand = self.strand_enum()?;
        let span = orient_interval(self.span.0, self.span.1, strand, tx_len);
        if span.1 < span.0 {
            return None;
        }
        let mut introns: Vec<Span> = self
            .introns
            .iter()
            .map(|&(a, b)| orient_interval(a, b, strand, tx_len))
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

fn percent_decode(input: &str) -> String {
    let b = input.as_bytes();
    if !b.contains(&b'%') {
        return input.to_owned();
    }
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0);
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(h), Some(l)) = (
                (b[i + 1] as char).to_digit(16),
                (b[i + 2] as char).to_digit(16),
            )
        {
            out.push(((h << 4) | l) as u8);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn parse_attributes(text: &str) -> HashMap<String, String> {
    let mut attrs = HashMap::new();
    for item in text.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let Some((k, v)) = item.split_once('=') else {
            continue;
        };
        let k = k.trim();
        let norm = if k.ends_with("ID")
            && k.len() > 2
            && k[..k.len() - 2].bytes().all(|b| b.is_ascii_digit())
        {
            "ID"
        } else {
            k
        };
        attrs.insert(norm.to_owned(), percent_decode(v.trim()));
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
    r: &mut R,
    src: &str,
) -> Result<Vec<Transcript>, String> {
    type Meta = (String, String, String, Option<Span>);
    let (mut meta, mut tx_idx): (HashMap<String, Meta>, HashMap<String, usize>) =
        Default::default();
    let (mut raw_txs, mut children) = (Vec::new(), Vec::new());

    let (mut line, mut lno) = (String::new(), 0usize);
    while r.read_line(&mut line).map_err(|e| format!("{src}: {e}"))? > 0 {
        lno += 1;
        let s = line.trim_end_matches(&['\r', '\n'][..]);
        let next = || {
            if s.is_empty() || s.starts_with('#') {
                return None;
            }
            let cols: Vec<&str> = s.split('\t').collect();
            if cols.len() != 9 {
                println!("{src}:{lno}: malformed GFF3 line");
                return None;
            }
            let (Ok(start), Ok(end)) = (cols[3].parse::<i64>(), cols[4].parse::<i64>()) else {
                println!("{src}:{lno}: malformed coordinates");
                return None;
            };
            if start > end {
                println!("{src}:{lno}: start exceeds end");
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
        if let Some((seqid, feat, strand, iv, attrs)) = next() {
            let get = |k| attrs.get(k).filter(|v| !v.is_empty());
            match feat {
                "gene" => {
                    if let Some(gid) = get("ID").or_else(|| get("Name")) {
                        meta.insert(
                            gid.clone(),
                            (seqid.into(), strand.into(), gid.clone(), None),
                        );
                    }
                }
                "mRNA" | "transcript" => {
                    if let Some(tid) = get("ID") {
                        let gid = get("Parent").unwrap_or(tid);
                        let tr = RawTx {
                            seqid: seqid.into(),
                            strand: strand.into(),
                            gid: gid.clone(),
                            tid: tid.clone(),
                            tx_span: Some(iv),
                            ..Default::default()
                        };
                        if let Some(&idx) = tx_idx.get(tid) {
                            raw_txs[idx] = tr;
                        } else {
                            tx_idx.insert(tid.clone(), raw_txs.len());
                            raw_txs.push(tr);
                        }
                        meta.entry(gid.clone())
                            .or_insert_with(|| (seqid.into(), strand.into(), gid.clone(), None));
                    } else {
                        println!("{src}:{lno}: transcript without ID");
                    }
                }
                "exon" | "CDS" | "intron" => {
                    if let Some(parent) = get("Parent") {
                        children.push((
                            parent.clone(),
                            feat.as_bytes()[0],
                            seqid.to_owned(),
                            strand.to_owned(),
                            iv,
                        ));
                    } else {
                        println!("{src}:{lno}: {feat} without Parent");
                    }
                }
                _ => {
                    if let Some(id) = get("ID") {
                        let gid = get("Parent")
                            .and_then(|v| v.split(',').next())
                            .filter(|v| !v.is_empty())
                            .unwrap_or(id);
                        meta.insert(
                            id.clone(),
                            (seqid.into(), strand.into(), gid.into(), Some(iv)),
                        );
                    }
                }
            }
        }
        line.clear();
    }

    for (parents, kind, seqid, strand, iv) in children {
        for p in parents.split(',') {
            let idx = *tx_idx.entry(p.to_owned()).or_insert_with(|| {
                let (s, st, g, sp) = meta
                    .get(p)
                    .cloned()
                    .unwrap_or_else(|| (seqid.clone(), strand.clone(), p.to_owned(), None));
                raw_txs.push(RawTx {
                    seqid: s,
                    strand: st,
                    gid: g,
                    tid: p.to_owned(),
                    tx_span: sp,
                    ..Default::default()
                });
                raw_txs.len() - 1
            });
            match kind {
                b'e' => raw_txs[idx].exon.push(iv),
                b'C' => raw_txs[idx].cds.push(iv),
                _ => raw_txs[idx].intron.push(iv),
            }
        }
    }

    let to_introns = |sp: &[Span]| -> Vec<Span> {
        sp.windows(2)
            .filter_map(|w| (w[1].0 > w[0].1 + 1).then_some((w[0].1 + 1, w[1].0 - 1)))
            .collect()
    };
    Ok(raw_txs
        .into_par_iter()
        .filter_map(|raw| {
            let (exon, cds, intron) = (merge(&raw.exon), merge(&raw.cds), merge(&raw.intron));
            let mut span = if !exon.is_empty() {
                (exon[0].0, exon.last().unwrap().1)
            } else if !cds.is_empty() {
                (cds[0].0, cds.last().unwrap().1)
            } else if let Some(sp) = raw.tx_span {
                sp
            } else if !intron.is_empty() {
                (intron[0].0 - 1, intron.last().unwrap().1 + 1)
            } else {
                return None;
            };
            if let (Some(&(ilo, _)), Some(&(_, ihi))) = (intron.first(), intron.last()) {
                span = (span.0.min(ilo - 1), span.1.max(ihi + 1));
            }
            let introns = if !intron.is_empty() {
                intron
            } else if !exon.is_empty() {
                to_introns(&exon)
            } else {
                to_introns(&cds)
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
    let mut r = TextReader::open(path).map_err(|e| format!("{label}: {e}"))?;
    let txs = parse_gff3_from(r.reader(), &label)?;
    r.finish().map_err(|e| format!("{label}: {e}"))?;
    Ok(txs)
}
