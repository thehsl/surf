use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};

use rayon::prelude::*;

use crate::gff3::{Gff3Dataset, RefinedTx, Span, Transcript};
use crate::seq::Strand;

const IO_BUF: usize = 1 << 20;

fn wait_child(child: Option<Child>, op: &str) -> io::Result<()> {
    if let Some(mut c) = child
        && !c.wait()?.success()
    {
        return Err(io::Error::other(format!("gzip {op} failed")));
    }
    Ok(())
}

fn is_gzip(path: &Path) -> bool {
    path.to_str().is_some_and(|s| s.ends_with(".gz"))
}

pub struct TextReader {
    inner: Box<dyn BufRead>,
    child: Option<Child>,
}

impl TextReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        let (inner, child): (Box<dyn BufRead>, Option<Child>) = if is_gzip(path) {
            let mut child = Command::new("gzip")
                .args(["-dc"])
                .arg(path)
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()?;
            let stdout = child
                .stdout
                .take()
                .ok_or_else(|| io::Error::other("gzip"))?;
            (
                Box::new(BufReader::with_capacity(IO_BUF, stdout)),
                Some(child),
            )
        } else {
            (
                Box::new(BufReader::with_capacity(IO_BUF, File::open(path)?)),
                None,
            )
        };
        Ok(Self { inner, child })
    }

    pub fn reader(&mut self) -> &mut dyn BufRead {
        &mut *self.inner
    }

    pub fn finish(self) -> io::Result<()> {
        drop(self.inner);
        wait_child(self.child, "decompression")
    }
}

pub struct TextWriter {
    inner: Option<Box<dyn Write>>,
    child: Option<Child>,
}

impl TextWriter {
    pub fn create(path: &Path) -> io::Result<Self> {
        let file = File::create(path)?;
        let (inner, child): (Box<dyn Write>, Option<Child>) = if is_gzip(path) {
            let mut child = Command::new("gzip")
                .arg("-c")
                .stdin(Stdio::piped())
                .stdout(Stdio::from(file))
                .stderr(Stdio::inherit())
                .spawn()?;
            let stdin = child.stdin.take().ok_or_else(|| io::Error::other("gzip"))?;
            (
                Box::new(BufWriter::with_capacity(IO_BUF, stdin)),
                Some(child),
            )
        } else {
            (Box::new(BufWriter::with_capacity(IO_BUF, file)), None)
        };
        Ok(Self {
            inner: Some(inner),
            child,
        })
    }

    pub fn writer(&mut self) -> &mut dyn Write {
        self.inner.as_deref_mut().expect("writer finished")
    }

    pub fn finish(mut self) -> io::Result<()> {
        if let Some(mut writer) = self.inner.take() {
            writer.flush()?;
        }
        wait_child(self.child, "compression")
    }
}

pub fn default_output(gff3_path: &Path, suffix: &str) -> std::path::PathBuf {
    let name = gff3_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let stem = [".gff3.gz", ".gff3", ".gff.gz", ".gff"]
        .iter()
        .find_map(|s| name.strip_suffix(s))
        .unwrap_or(name);
    gff3_path.with_file_name(format!("{stem}{suffix}"))
}

pub fn write_bed_to<W: Write + ?Sized>(
    writer: &mut W,
    transcripts: &[Transcript],
    source: &str,
) -> Result<(), String> {
    let mut rows: Vec<_> = transcripts
        .par_iter()
        .flat_map_iter(|tr| {
            tr.introns
                .iter()
                .filter_map(move |&(intron_start, intron_end)| {
                    (intron_start >= 1 && intron_end >= intron_start).then_some((
                        tr.seqid.as_str(),
                        intron_start - 1,
                        intron_end,
                        tr.gid.as_str(),
                    ))
                })
        })
        .collect();
    rows.par_sort_unstable();
    rows.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1 && a.2 == b.2);
    let mut counts: HashMap<(&str, &str), usize> = HashMap::new();
    for (chrom, start, end, gid) in rows {
        let idx = counts.entry((chrom, gid)).or_insert(0);
        *idx += 1;
        writeln!(writer, "{chrom}\t{start}\t{end}\t{gid}.intron{idx}")
            .map_err(|e| format!("{source}: write error: {e}"))?;
    }
    Ok(())
}

pub fn write_bed(path: &Path, transcripts: &[Transcript]) -> Result<(), String> {
    let label = path.display().to_string();
    let mut writer = TextWriter::create(path).map_err(|e| format!("{label}: {e}"))?;
    write_bed_to(writer.writer(), transcripts, &label)?;
    writer.finish().map_err(|e| format!("{label}: {e}"))
}

pub fn compute_cds_phases(cds: &[Span], strand: Strand) -> Vec<u8> {
    let mut phases = vec![0u8; cds.len()];
    let mut cum_len = 0i64;
    let mut step = |i: usize| {
        phases[i] = ((3 - (cum_len % 3)) % 3) as u8;
        cum_len += (cds[i].1 - cds[i].0 + 1).max(0);
    };
    if strand == Strand::Plus {
        (0..cds.len()).for_each(&mut step);
    } else {
        (0..cds.len()).rev().for_each(&mut step);
    }
    phases
}

pub fn write_gff3_to<W: Write + ?Sized>(
    writer: &mut W,
    dataset: &Gff3Dataset,
    source: &str,
) -> Result<(), String> {
    let mut writeln_checked = |line: std::fmt::Arguments<'_>| {
        writer
            .write_fmt(line)
            .and_then(|()| writer.write_all(b"\n"))
            .map_err(|e| format!("{source}: write error: {e}"))
    };
    let mut wrote_version = false;
    for header in &dataset.headers {
        wrote_version |= header.starts_with("##gff-version");
        writeln_checked(format_args!("{header}"))?;
    }
    if !wrote_version {
        writeln_checked(format_args!("##gff-version 3"))?;
    }
    let mut by_gene: BTreeMap<(&str, &str), Vec<&RefinedTx>> = BTreeMap::new();
    for tr in dataset.txs.iter().filter(|tr| !tr.pruned) {
        by_gene.entry((&tr.seqid, &tr.gid)).or_default().push(tr);
    }
    for ((seqid, gid), group) in by_gene {
        let (g_lo, g_hi) = group.iter().fold((i64::MAX, i64::MIN), |(lo, hi), tr| {
            let (t_lo, t_hi) = tr.span();
            (lo.min(t_lo), hi.max(t_hi))
        });
        let (g_src, g_strand, g_score) = match dataset.gene_meta.get(gid) {
            Some(gm) => (gm.1.as_str(), gm.2, gm.3.as_str()),
            None => (group[0].source.as_str(), group[0].strand, "."),
        };
        let gst = if g_strand == Strand::Plus { "+" } else { "-" };
        writeln_checked(format_args!(
            "{seqid}\t{g_src}\tgene\t{g_lo}\t{g_hi}\t{g_score}\t{gst}\t.\tID={gid}"
        ))?;
        for tr in group {
            if !tr.modified && !tr.raw_lines.is_empty() {
                for raw in &tr.raw_lines {
                    writeln_checked(format_args!("{raw}"))?;
                }
                continue;
            }
            let (t_lo, t_hi) = tr.span();
            let st = if tr.strand == Strand::Plus { "+" } else { "-" };
            writeln_checked(format_args!(
                "{}\t{}\t{}\t{t_lo}\t{t_hi}\t{}\t{st}\t.\tID={};Parent={}",
                tr.seqid, tr.source, tr.tx_feature, tr.score, tr.tid, tr.gid
            ))?;
            let phases = compute_cds_phases(&tr.cds, tr.strand);
            for (kind, tag, spans, opt_phases) in [
                ("exon", "exon", tr.exons.as_slice(), None),
                ("five_prime_UTR", "utr5", tr.utr5.as_slice(), None),
                ("CDS", "CDS", tr.cds.as_slice(), Some(phases.as_slice())),
                ("three_prime_UTR", "utr3", tr.utr3.as_slice(), None),
            ] {
                for (idx, &(a, b)) in spans.iter().enumerate() {
                    let phase = opt_phases.map_or(b'.', |p| b'0' + p[idx]) as char;
                    writeln_checked(format_args!(
                        "{}\t{}\t{kind}\t{a}\t{b}\t.\t{st}\t{phase}\tID={}.{tag}.{};Parent={}",
                        tr.seqid,
                        tr.source,
                        tr.tid,
                        idx + 1,
                        tr.tid
                    ))?;
                }
            }
        }
    }
    for line in &dataset.passthrough {
        writeln_checked(format_args!("{line}"))?;
    }
    Ok(())
}

pub fn write_gff3(path: &Path, dataset: &Gff3Dataset) -> Result<(), String> {
    let label = path.display().to_string();
    let mut writer = TextWriter::create(path).map_err(|e| format!("{label}: {e}"))?;
    write_gff3_to(writer.writer(), dataset, &label)?;
    writer.finish().map_err(|e| format!("{label}: {e}"))
}
