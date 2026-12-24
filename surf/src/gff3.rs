use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Write};
use std::path::Path;

use crate::io::{TextReader, TextWriter, compute_cds_phases};
use crate::seq::{Strand, orient_interval};

pub type Span = (i64, i64);

#[derive(Clone, Debug)]
pub struct TxCore {
    pub seqid: String,
    pub strand: Strand,
    pub gid: String,
    pub tid: String,
    pub cds: Vec<Span>,
}

impl TxCore {
    pub fn oriented_cds(&self, seq_len: i64) -> Vec<Span> {
        let mut out: Vec<Span> = self
            .cds
            .iter()
            .map(|&(a, b)| orient_interval(a, b, self.strand, seq_len))
            .filter(|&(a, b)| a >= 1 && b >= a && b <= seq_len)
            .collect();
        out.sort_unstable();
        out
    }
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

fn attr_value<'a>(text: &'a str, target: &str) -> Option<&'a str> {
    for item in text.split(';') {
        let item = item.trim();
        let Some((k, v)) = item.split_once('=') else {
            continue;
        };
        let k = k.trim();
        let key = if target == "ID"
            && k.ends_with("ID")
            && k.len() > 2
            && k[..k.len() - 2].bytes().all(|b| b.is_ascii_digit())
        {
            "ID"
        } else {
            k
        };
        if key == target {
            let val = v.trim();
            return (!val.is_empty()).then_some(val);
        }
    }
    None
}

pub fn scan_cds_gff3_from<R: BufRead + ?Sized>(
    reader: &mut R,
    source: &str,
) -> Result<Vec<TxCore>, String> {
    let mut tx_order: Vec<String> = Vec::new();
    let mut tx_meta: HashMap<String, (String, Strand, String)> = HashMap::new();
    let mut tx_cds: HashMap<String, Vec<Span>> = HashMap::new();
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
        if !t.is_empty() && !t.starts_with('#') {
            let mut cols = t.split('\t');
            let (
                Some(seqid),
                Some(_),
                Some(kind),
                Some(s_str),
                Some(e_str),
                Some(_),
                Some(st_str),
                Some(_),
                Some(attrs),
            ) = (
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
            )
            else {
                line.clear();
                continue;
            };
            if cols.next().is_some() {
                line.clear();
                continue;
            }
            if matches!(kind, "mRNA" | "transcript" | "CDS")
                && let (Ok(s), Ok(e), Some(strand)) = (
                    s_str.parse::<i64>(),
                    e_str.parse::<i64>(),
                    Strand::parse(st_str),
                )
                && s <= e
            {
                if matches!(kind, "mRNA" | "transcript") {
                    if let Some(raw_id) = attr_value(attrs, "ID") {
                        let tid = percent_decode(raw_id);
                        let gid = attr_value(attrs, "Parent")
                            .and_then(|v| v.split(',').next())
                            .filter(|v| !v.is_empty())
                            .map(percent_decode)
                            .unwrap_or_else(|| tid.clone());
                        if !tx_meta.contains_key(&tid) {
                            tx_order.push(tid.clone());
                        }
                        tx_meta.insert(tid, (seqid.to_owned(), strand, gid));
                    }
                } else if let Some(raw_parent) = attr_value(attrs, "Parent") {
                    for raw_pid in raw_parent.split(',').filter(|v| !v.is_empty()) {
                        let pid = percent_decode(raw_pid);
                        if !tx_meta.contains_key(&pid) {
                            tx_meta.insert(pid.clone(), (seqid.to_owned(), strand, pid.clone()));
                            tx_order.push(pid.clone());
                        }
                        tx_cds.entry(pid).or_default().push((s, e));
                    }
                }
            }
        }
        line.clear();
    }
    let mut txs = Vec::with_capacity(tx_cds.len());
    for tid in tx_order {
        let Some(raw_cds) = tx_cds.remove(&tid) else {
            tx_meta.remove(&tid);
            continue;
        };
        let (seqid, strand, gid) = tx_meta.remove(&tid).unwrap();
        let cds = merge(&raw_cds);
        txs.push(TxCore {
            seqid,
            strand,
            gid,
            tid,
            cds,
        });
    }
    Ok(txs)
}

pub fn scan_cds_gff3(path: &Path) -> Result<Vec<TxCore>, String> {
    let label = path.display().to_string();
    let mut r = TextReader::open(path).map_err(|e| format!("{label}: {e}"))?;
    let txs = scan_cds_gff3_from(r.reader(), &label)?;
    r.finish().map_err(|e| format!("{label}: {e}"))?;
    Ok(txs)
}

pub struct ModTx {
    pub old_lo: i64,
    pub old_hi: i64,
    pub new_cds: Vec<Span>,
    pub old_exons: Vec<Span>,
    pub meta: Option<(String, String, Strand)>,
}

fn filter_parent_attr(attrs: &str, modified: &HashMap<String, ModTx>) -> Option<String> {
    let mut out = Vec::new();
    for item in attrs.split(';') {
        let trimmed = item.trim();
        if let Some((k, v)) = trimmed.split_once('=')
            && k.trim() == "Parent"
        {
            let kept: Vec<&str> = v
                .trim()
                .split(',')
                .filter(|tok| !tok.is_empty() && !modified.contains_key(&percent_decode(tok)))
                .collect();
            if kept.is_empty() {
                return None;
            }
            out.push(format!("{}={}", k.trim(), kept.join(",")));
        } else {
            out.push(item.to_owned());
        }
    }
    Some(out.join(";"))
}

fn merged_exons(old_exons: &[Span], old_lo: i64, old_hi: i64, new_cds: &[Span]) -> Vec<Span> {
    let mut out = Vec::new();
    out.extend(old_exons.iter().copied().filter(|ex| ex.1 < old_lo));
    out.extend_from_slice(new_cds);
    if let Some(ov) = old_exons.iter().find(|ex| ex.0 < old_lo && ex.1 >= old_lo) {
        let i = out.iter().position(|&ex| ex == new_cds[0]).unwrap();
        out[i].0 = ov.0;
    }
    if let Some(ov) = old_exons.iter().find(|ex| ex.0 <= old_hi && ex.1 > old_hi) {
        out.last_mut().unwrap().1 = ov.1;
    }
    out.extend(old_exons.iter().copied().filter(|ex| ex.0 > old_hi));
    merge(&out)
}

fn flush_modified<W: Write + ?Sized>(
    writer: &mut W,
    modified: &mut HashMap<String, ModTx>,
    ready_only: bool,
    source: &str,
) -> Result<(), String> {
    let mut tids: Vec<String> = modified
        .iter()
        .filter(|(_, m)| !ready_only || m.meta.is_some())
        .map(|(k, _)| k.clone())
        .collect();
    if tids.is_empty() {
        return Ok(());
    }
    tids.sort_unstable();
    let mut by_tid = BTreeMap::new();
    for tid in tids {
        if let Some(m) = modified.remove(&tid) {
            by_tid.insert(tid, m);
        }
    }
    for (tid, m) in by_tid {
        let Some((seqid, src, strand)) = m.meta else {
            continue;
        };
        let st = if strand == Strand::Plus { "+" } else { "-" };
        let old_ex = merge(&m.old_exons);
        let exons = if old_ex.is_empty() {
            m.new_cds.clone()
        } else {
            merged_exons(&old_ex, m.old_lo, m.old_hi, &m.new_cds)
        };
        let phases = compute_cds_phases(&m.new_cds, strand);
        for (kind, tag, spans, ph) in [
            ("exon", "exon", exons.as_slice(), None),
            ("CDS", "CDS", m.new_cds.as_slice(), Some(phases.as_slice())),
        ] {
            for (i, &(a, b)) in spans.iter().enumerate() {
                let phase = ph.map_or(b'.', |p| b'0' + p[i]) as char;
                writeln!(
                    writer,
                    "{seqid}\t{src}\t{kind}\t{a}\t{b}\t.\t{st}\t{phase}\tID={tid}.{tag}.{};Parent={tid}",
                    i + 1
                )
                .map_err(|e| format!("{source}: write error: {e}"))?;
            }
        }
    }
    Ok(())
}

pub fn rewrite_gff3_from<R: BufRead + ?Sized, W: Write + ?Sized>(
    reader: &mut R,
    writer: &mut W,
    mut modified: HashMap<String, ModTx>,
    in_source: &str,
    out_source: &str,
) -> Result<(), String> {
    let mut wrote_ver = false;
    let mut saw_body = false;
    let mut line = String::new();
    let emit = |w: &mut W, s: &str| -> Result<(), String> {
        w.write_all(s.as_bytes())
            .and_then(|()| w.write_all(b"\n"))
            .map_err(|e| format!("{out_source}: write error: {e}"))
    };
    while reader
        .read_line(&mut line)
        .map_err(|e| format!("{in_source}: {e}"))?
        > 0
    {
        let t = line.trim_end_matches(&['\r', '\n'][..]);
        if t == "##FASTA" {
            break;
        }
        if t.starts_with("###") {
            flush_modified(writer, &mut modified, true, out_source)?;
            emit(writer, t)?;
            line.clear();
            continue;
        }
        if t.starts_with('#') {
            wrote_ver |= t.starts_with("##gff-version");
            emit(writer, t)?;
            line.clear();
            continue;
        }
        if t.is_empty() {
            emit(writer, t)?;
            line.clear();
            continue;
        }
        if !saw_body {
            if !wrote_ver {
                emit(writer, "##gff-version 3")?;
                wrote_ver = true;
            }
            saw_body = true;
        }
        let cols: Vec<&str> = t.split('\t').collect();
        if cols.len() == 9
            && let (Ok(s), Ok(e), Some(strand)) = (
                cols[3].parse::<i64>(),
                cols[4].parse::<i64>(),
                Strand::parse(cols[6]),
            )
            && s <= e
        {
            match cols[2] {
                "mRNA" | "transcript" => {
                    if let Some(raw_id) = attr_value(cols[8], "ID") {
                        let tid = percent_decode(raw_id);
                        if let Some(m) = modified.get_mut(&tid) {
                            m.meta = Some((cols[0].to_owned(), cols[1].to_owned(), strand));
                        }
                    }
                    emit(writer, t)?;
                }
                "CDS" | "exon" | "intron" => {
                    if let Some(raw_parent) = attr_value(cols[8], "Parent") {
                        let mut any_mod = false;
                        for raw_pid in raw_parent.split(',').filter(|v| !v.is_empty()) {
                            let pid = percent_decode(raw_pid);
                            if let Some(m) = modified.get_mut(&pid) {
                                any_mod = true;
                                m.meta.get_or_insert_with(|| {
                                    (cols[0].to_owned(), cols[1].to_owned(), strand)
                                });
                                if cols[2] == "exon" {
                                    m.old_exons.push((s, e));
                                }
                            }
                        }
                        if !any_mod {
                            emit(writer, t)?;
                        } else if let Some(new_attrs) = filter_parent_attr(cols[8], &modified) {
                            writeln!(
                                writer,
                                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{new_attrs}",
                                cols[0],
                                cols[1],
                                cols[2],
                                cols[3],
                                cols[4],
                                cols[5],
                                cols[6],
                                cols[7]
                            )
                            .map_err(|e| format!("{out_source}: write error: {e}"))?;
                        }
                    } else {
                        emit(writer, t)?;
                    }
                }
                _ => emit(writer, t)?,
            }
        } else {
            emit(writer, t)?;
        }
        line.clear();
    }
    if !wrote_ver {
        emit(writer, "##gff-version 3")?;
    }
    flush_modified(writer, &mut modified, false, out_source)?;
    Ok(())
}

pub fn rewrite_gff3(
    in_path: &Path,
    out_path: &Path,
    modified: HashMap<String, ModTx>,
) -> Result<(), String> {
    let in_label = in_path.display().to_string();
    let out_label = out_path.display().to_string();
    let mut r = TextReader::open(in_path).map_err(|e| format!("{in_label}: {e}"))?;
    let mut w = TextWriter::create(out_path).map_err(|e| format!("{out_label}: {e}"))?;
    rewrite_gff3_from(r.reader(), w.writer(), modified, &in_label, &out_label)?;
    r.finish().map_err(|e| format!("{in_label}: {e}"))?;
    w.finish().map_err(|e| format!("{out_label}: {e}"))
}
