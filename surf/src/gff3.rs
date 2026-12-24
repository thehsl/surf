use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use crate::io::TextReader;
use crate::seq::{Strand, orient_interval};

pub type Span = (i64, i64);

pub struct SpliceSites<'a> {
    pub tx: &'a Tx,
    pub donors: Vec<i64>,
    pub acceptors: Vec<i64>,
}

#[derive(Clone, Debug)]
pub struct Tx {
    pub seqid: String,
    pub strand: Strand,
    pub source: String,
    pub gid: String,
    pub tid: String,
    pub tx_feature: String,
    pub score: String,
    pub tx_span: Option<Span>,
    pub cds: Vec<Span>,
    pub exons: Vec<Span>,
    pub utr5: Vec<Span>,
    pub utr3: Vec<Span>,
    pub raw_introns: Vec<Span>,
    pub raw_lines: Vec<String>,
    pub modified: bool,
}

impl Tx {
    pub fn span(&self) -> Span {
        let mut s = match (self.exons.first(), self.cds.first(), self.tx_span) {
            (Some(a), Some(b), _) => (
                a.0.min(b.0),
                self.exons.last().unwrap().1.max(self.cds.last().unwrap().1),
            ),
            (Some(a), None, _) => (a.0, self.exons.last().unwrap().1),
            (None, Some(b), _) => (b.0, self.cds.last().unwrap().1),
            (None, None, Some(sp)) => sp,
            (None, None, None) => (
                self.raw_introns[0].0 - 1,
                self.raw_introns.last().unwrap().1 + 1,
            ),
        };
        if let (Some(&(fs, _)), Some(&(_, le))) =
            (self.raw_introns.first(), self.raw_introns.last())
        {
            s = (s.0.min(fs - 1), s.1.max(le + 1));
        }
        s
    }

    pub fn introns(&self) -> Vec<Span> {
        if !self.raw_introns.is_empty() {
            self.raw_introns.clone()
        } else if !self.exons.is_empty() {
            gaps(&self.exons)
        } else {
            gaps(&self.cds)
        }
    }

    pub fn oriented(&self, seq_len: i64, use_cds: bool) -> Option<(Span, Vec<Span>)> {
        let raw_span = if use_cds {
            (self.cds[0].0, self.cds.last()?.1)
        } else {
            self.span()
        };
        let span = orient_interval(raw_span.0, raw_span.1, self.strand, seq_len);
        if span.1 < span.0 {
            return None;
        }
        let raw_introns = if use_cds {
            gaps(&self.cds)
        } else {
            self.introns()
        };
        let mut introns: Vec<Span> = raw_introns
            .into_iter()
            .map(|(s, e)| orient_interval(s, e, self.strand, seq_len))
            .filter(|&(s, e)| s > span.0 && e < span.1 && e >= s + 3)
            .collect();
        introns.sort_unstable();
        Some((span, introns))
    }

    pub fn apply_cds(&mut self, mut new_cds: Vec<Span>) {
        new_cds.sort_unstable();
        if new_cds.is_empty() || new_cds == self.cds {
            return;
        }
        let (old_lo, old_hi) = (self.cds[0].0, self.cds.last().unwrap().1);
        let (keep_lo, keep_hi) = (new_cds[0].0 == old_lo, new_cds.last().unwrap().1 == old_hi);
        let mut new_exons = Vec::new();
        if keep_lo {
            new_exons.extend(self.exons.iter().copied().filter(|ex| ex.1 < old_lo));
        }
        new_exons.extend_from_slice(&new_cds);
        if keep_lo && let Some(ov) = self.exons.iter().find(|ex| ex.0 < old_lo && ex.1 >= old_lo) {
            let i = new_exons.iter().position(|&ex| ex == new_cds[0]).unwrap();
            new_exons[i].0 = ov.0;
        }
        if keep_hi {
            if let Some(ov) = self.exons.iter().find(|ex| ex.0 <= old_hi && ex.1 > old_hi) {
                new_exons.last_mut().unwrap().1 = ov.1;
            }
            new_exons.extend(self.exons.iter().copied().filter(|ex| ex.0 > old_hi));
        }
        if !keep_lo {
            if self.strand == Strand::Plus {
                self.utr5.clear();
            } else {
                self.utr3.clear();
            }
        }
        if !keep_hi {
            if self.strand == Strand::Plus {
                self.utr3.clear();
            } else {
                self.utr5.clear();
            }
        }
        self.exons = merge(&new_exons);
        self.cds = new_cds;
        self.modified = true;
    }
}

pub struct Gff3 {
    pub headers: Vec<String>,
    pub gene_meta: HashMap<String, (String, Strand, String)>,
    pub txs: Vec<Tx>,
    pub passthrough: Vec<String>,
}

pub fn gaps(spans: &[Span]) -> Vec<Span> {
    spans
        .windows(2)
        .filter_map(|w| (w[1].0 > w[0].1 + 1).then_some((w[0].1 + 1, w[1].0 - 1)))
        .collect()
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
    let bytes = input.as_bytes();
    if !bytes.contains(&b'%') {
        return input.to_owned();
    }
    let (mut out, mut i) = (Vec::with_capacity(bytes.len()), 0);
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            )
        {
            out.push(((hi << 4) | lo) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn parse_attributes(text: &str) -> HashMap<String, String> {
    text.split(';')
        .map(str::trim)
        .filter_map(|item| {
            let (k, v) = item.split_once('=')?;
            let k = k.trim();
            let key = if k.ends_with("ID")
                && k.len() > 2
                && k[..k.len() - 2].bytes().all(|b| b.is_ascii_digit())
            {
                "ID"
            } else {
                k
            };
            Some((key.to_owned(), percent_decode(v.trim())))
        })
        .collect()
}

pub fn parse_gff3_from<R: BufRead + ?Sized>(reader: &mut R, source: &str) -> Result<Gff3, String> {
    let (mut headers, mut passthrough, mut tx_order) = (Vec::new(), Vec::new(), Vec::new());
    let mut gene_meta = HashMap::new();
    let mut meta = HashMap::new();
    let mut tx_meta = HashMap::new();
    let mut tx_spans: HashMap<String, [Vec<Span>; 5]> = HashMap::new();
    let mut tx_raw: HashMap<String, Vec<String>> = HashMap::new();
    let mut line = String::new();
    while reader
        .read_line(&mut line)
        .map_err(|e| format!("{source}: {e}"))?
        > 0
    {
        let t = line.trim_end_matches(&['\r', '\n'][..]);
        if t == "##FASTA" {
            break;
        }
        if t.starts_with('#') {
            if !t.starts_with("###") {
                headers.push(t.to_owned());
            }
        } else if !t.is_empty() {
            let cols: Vec<&str> = t.split('\t').collect();
            let parsed = (cols.len() == 9).then(|| {
                Some((
                    cols[3].parse::<i64>().ok()?,
                    cols[4].parse::<i64>().ok()?,
                    Strand::parse(cols[6])?,
                ))
            });
            if let Some(Some((s, e, strand))) = parsed {
                if s <= e {
                    let attrs = parse_attributes(cols[8]);
                    let get = |k| attrs.get(k).filter(|v| !v.is_empty());
                    let iv = (s, e);
                    match cols[2] {
                        "gene" => match get("ID") {
                            Some(gid) => {
                                gene_meta
                                    .insert(gid.clone(), (cols[1].into(), strand, cols[5].into()));
                                meta.insert(
                                    gid.clone(),
                                    (
                                        cols[0].to_owned(),
                                        cols[1].to_owned(),
                                        strand,
                                        gid.clone(),
                                        cols[5].to_owned(),
                                        None,
                                    ),
                                );
                            }
                            None => passthrough.push(t.to_owned()),
                        },
                        "mRNA" | "transcript" => match get("ID") {
                            Some(tid) => {
                                let gid = get("Parent")
                                    .and_then(|v| v.split(',').next())
                                    .filter(|v| !v.is_empty())
                                    .unwrap_or(tid);
                                if !tx_meta.contains_key(tid) {
                                    tx_order.push(tid.clone());
                                }
                                tx_meta.insert(
                                    tid.clone(),
                                    (
                                        cols[0].into(),
                                        cols[1].into(),
                                        strand,
                                        gid.into(),
                                        cols[2].into(),
                                        cols[5].into(),
                                        Some(iv),
                                    ),
                                );
                                tx_raw.entry(tid.clone()).or_default().push(t.into());
                            }
                            None => passthrough.push(t.to_owned()),
                        },
                        "CDS"
                        | "exon"
                        | "five_prime_UTR"
                        | "three_prime_UTR"
                        | "intron"
                        | "start_codon"
                        | "stop_codon"
                        | "transcription_start_site"
                        | "transcription_end_site" => match get("Parent") {
                            Some(parent) => {
                                let slot = match cols[2] {
                                    "exon" => Some(0),
                                    "five_prime_UTR" => Some(1),
                                    "CDS" => Some(2),
                                    "three_prime_UTR" => Some(3),
                                    "intron" => Some(4),
                                    _ => None,
                                };
                                for pid in parent.split(',').filter(|v| !v.is_empty()) {
                                    if !tx_meta.contains_key(pid) {
                                        let m = meta.get(pid).map_or_else(
                                            || {
                                                (
                                                    cols[0].into(),
                                                    cols[1].into(),
                                                    strand,
                                                    pid.to_owned(),
                                                    "mRNA".into(),
                                                    ".".into(),
                                                    None,
                                                )
                                            },
                                            |gm| {
                                                (
                                                    gm.0.clone(),
                                                    gm.1.clone(),
                                                    gm.2,
                                                    gm.3.clone(),
                                                    "mRNA".into(),
                                                    gm.4.clone(),
                                                    gm.5,
                                                )
                                            },
                                        );
                                        tx_meta.insert(pid.to_owned(), m);
                                        tx_order.push(pid.to_owned());
                                    }
                                    tx_raw.entry(pid.to_owned()).or_default().push(t.into());
                                    if let Some(k) = slot {
                                        tx_spans.entry(pid.to_owned()).or_default()[k].push(iv);
                                    }
                                }
                            }
                            None => passthrough.push(t.to_owned()),
                        },
                        _ => {
                            if let Some(id) = get("ID") {
                                let gid = get("Parent")
                                    .and_then(|v| v.split(',').next())
                                    .filter(|v| !v.is_empty())
                                    .unwrap_or(id);
                                meta.insert(
                                    id.clone(),
                                    (
                                        cols[0].to_owned(),
                                        cols[1].to_owned(),
                                        strand,
                                        gid.to_owned(),
                                        cols[5].to_owned(),
                                        Some(iv),
                                    ),
                                );
                            }
                            passthrough.push(t.to_owned());
                        }
                    }
                }
            } else {
                passthrough.push(t.to_owned());
            }
        }
        line.clear();
    }
    let mut txs = Vec::new();
    for tid in tx_order {
        let sp = tx_spans.remove(&tid).unwrap_or_default().map(|v| merge(&v));
        let (seqid, src, strand, gid, tx_feature, score, tx_span) = tx_meta.remove(&tid).unwrap();
        let raw_lines = tx_raw.remove(&tid).unwrap_or_default();
        if sp[0].is_empty() && sp[2].is_empty() && tx_span.is_none() && sp[4].is_empty() {
            passthrough.extend(raw_lines);
            continue;
        }
        let [exons_raw, utr5, cds, utr3, raw_introns] = sp;
        let exons = if exons_raw.is_empty() {
            cds.clone()
        } else {
            exons_raw
        };
        txs.push(Tx {
            seqid,
            strand,
            source: src,
            gid,
            tid,
            tx_feature,
            score,
            tx_span,
            cds,
            exons,
            utr5,
            utr3,
            raw_introns,
            raw_lines,
            modified: false,
        });
    }
    Ok(Gff3 {
        headers,
        gene_meta,
        txs,
        passthrough,
    })
}

pub fn parse_gff3(path: &Path) -> Result<Gff3, String> {
    let label = path.display().to_string();
    let mut r = TextReader::open(path).map_err(|e| format!("{label}: {e}"))?;
    let ds = parse_gff3_from(r.reader(), &label)?;
    r.finish().map_err(|e| format!("{label}: {e}"))?;
    Ok(ds)
}
