use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use rayon::prelude::*;

use crate::gff3::{Gff3, Span, SpliceSites, Tx};
use crate::haar::{ComplexMapping, WaveletConfig};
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
            let mut c = Command::new("gzip")
                .args(["-dc"])
                .arg(path)
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()?;
            let out = c.stdout.take().ok_or_else(|| io::Error::other("gzip"))?;
            (Box::new(BufReader::with_capacity(IO_BUF, out)), Some(c))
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
            let mut c = Command::new("gzip")
                .arg("-c")
                .stdin(Stdio::piped())
                .stdout(Stdio::from(file))
                .stderr(Stdio::inherit())
                .spawn()?;
            let stdin = c.stdin.take().ok_or_else(|| io::Error::other("gzip"))?;
            (Box::new(BufWriter::with_capacity(IO_BUF, stdin)), Some(c))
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
        if let Some(mut w) = self.inner.take() {
            w.flush()?;
        }
        wait_child(self.child, "compression")
    }
}

pub struct CliArgs {
    pub gff3: PathBuf,
    pub fasta: PathBuf,
    pub output: Option<PathBuf>,
    pub flag: bool,
    pub wavelet: WaveletConfig,
}

fn parse_wavelet_sizes(raw: &str) -> Result<Vec<usize>, String> {
    let sizes = raw
        .split(',')
        .map(|part| {
            let n = part
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid wavelet size: '{part}'"))?;
            if n < 2 {
                return Err(format!("wavelet size must be >= 2: {n}"));
            }
            Ok(n)
        })
        .collect::<Result<Vec<_>, _>>()?;
    if sizes.is_empty() {
        return Err("wavelet size list must not be empty".into());
    }
    Ok(sizes)
}

pub fn parse_cli(short: &str, long: &str, usage: &str) -> Result<CliArgs, String> {
    let (mut pos, mut output, mut flag_on, mut sizes, mut mapping, mut args) =
        (Vec::new(), None, false, None, None, env::args().skip(1));
    let need_val = |args: &mut std::iter::Skip<env::Args>, flag: &str, val: Option<String>| {
        val.or_else(|| args.next())
            .ok_or_else(|| format!("argument {flag}: expected one argument"))
    };
    while let Some(arg) = args.next() {
        let (flag, val) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with('-') => (k, Some(v.to_owned())),
            _ => (arg.as_str(), None),
        };
        match flag {
            "-o" | "--output" => output = Some(PathBuf::from(need_val(&mut args, flag, val)?)),
            "-w" | "--wavelet" => {
                sizes = Some(parse_wavelet_sizes(&need_val(&mut args, flag, val)?)?)
            }
            "-m" | "--mapping" => {
                let raw = need_val(&mut args, flag, val)?;
                mapping = Some(if raw.eq_ignore_ascii_case("ortho") {
                    None
                } else {
                    Some(ComplexMapping::parse(&raw).ok_or_else(|| {
                        format!("invalid mapping '{raw}' (expected MK, WS, RY, or ortho)")
                    })?)
                });
            }
            f if (f == short || f == long) && val.is_none() => flag_on = true,
            f if f == short || f == long => {
                return Err(format!("argument {f}: does not take a value"));
            }
            _ if arg.starts_with('-') => return Err(format!("unrecognized arguments: {arg}")),
            _ => pos.push(PathBuf::from(arg)),
        }
    }
    if pos.len() != 2 {
        return Err(usage.into());
    }
    let wavelet = WaveletConfig {
        sizes: sizes.unwrap_or_else(|| WaveletConfig::default().sizes),
        mapping: mapping.flatten(),
    };
    Ok(CliArgs {
        gff3: pos.remove(0),
        fasta: pos.remove(0),
        output,
        flag: flag_on,
        wavelet,
    })
}

pub fn default_output(gff3_path: &Path, suffix: &str) -> PathBuf {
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

fn with_writer(
    path: &Path,
    f: impl FnOnce(&mut dyn Write, &str) -> Result<(), String>,
) -> Result<(), String> {
    let label = path.display().to_string();
    let mut w = TextWriter::create(path).map_err(|e| format!("{label}: {e}"))?;
    f(w.writer(), &label)?;
    w.finish().map_err(|e| format!("{label}: {e}"))
}

pub fn write_bed_to<W: Write + ?Sized>(
    writer: &mut W,
    preds: &[SpliceSites<'_>],
    source: &str,
) -> Result<(), String> {
    let mut rows: Vec<_> = preds
        .par_iter()
        .flat_map_iter(|p| {
            let st = if p.tx.strand == Strand::Plus {
                "+"
            } else {
                "-"
            };
            p.donors
                .iter()
                .map(move |&pos| (pos, "5ss"))
                .chain(p.acceptors.iter().map(move |&pos| (pos, "3ss")))
                .filter_map(move |(pos, k)| {
                    (pos >= 1).then_some((
                        p.tx.seqid.as_str(),
                        pos - 1,
                        pos,
                        st,
                        k,
                        p.tx.gid.as_str(),
                    ))
                })
        })
        .collect();
    rows.par_sort_unstable();
    rows.dedup_by(|a, b| (a.0, a.1, a.2, a.3, a.4) == (b.0, b.1, b.2, b.3, b.4));
    let mut counts: HashMap<(&str, &str, &str, &str), usize> = HashMap::new();
    for (chrom, start, end, st, kind, gid) in rows {
        let idx = counts.entry((chrom, st, kind, gid)).or_insert(0);
        *idx += 1;
        writeln!(
            writer,
            "{chrom}\t{start}\t{end}\t{gid}.{kind}{idx}\t.\t{st}"
        )
        .map_err(|e| format!("{source}: write error: {e}"))?;
    }
    Ok(())
}

pub fn write_bed(path: &Path, preds: &[SpliceSites<'_>]) -> Result<(), String> {
    with_writer(path, |w, label| write_bed_to(w, preds, label))
}

pub fn compute_cds_phases(cds: &[Span], strand: Strand) -> Vec<u8> {
    let (mut phases, mut cum) = (vec![0u8; cds.len()], 0i64);
    let mut step = |i: usize| {
        phases[i] = ((3 - (cum % 3)) % 3) as u8;
        cum += (cds[i].1 - cds[i].0 + 1).max(0);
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
    ds: &Gff3,
    source: &str,
) -> Result<(), String> {
    let mut wl = |args: std::fmt::Arguments<'_>| {
        writer
            .write_fmt(args)
            .and_then(|()| writer.write_all(b"\n"))
            .map_err(|e| format!("{source}: write error: {e}"))
    };
    let mut wrote_ver = false;
    for h in &ds.headers {
        wrote_ver |= h.starts_with("##gff-version");
        wl(format_args!("{h}"))?;
    }
    if !wrote_ver {
        wl(format_args!("##gff-version 3"))?;
    }
    let mut by_gene: BTreeMap<(&str, &str), Vec<&Tx>> = BTreeMap::new();
    let mut extra = Vec::new();
    for tr in &ds.txs {
        if tr.cds.is_empty() {
            extra.extend(tr.raw_lines.iter().map(String::as_str));
        } else {
            by_gene.entry((&tr.seqid, &tr.gid)).or_default().push(tr);
        }
    }
    for ((seqid, gid), group) in by_gene {
        let (g_lo, g_hi) = group.iter().fold((i64::MAX, i64::MIN), |(lo, hi), tr| {
            let (a, b) = tr.span();
            (lo.min(a), hi.max(b))
        });
        let (g_src, g_strand, g_score) = ds
            .gene_meta
            .get(gid)
            .map_or((group[0].source.as_str(), group[0].strand, "."), |m| {
                (m.0.as_str(), m.1, m.2.as_str())
            });
        let gst = if g_strand == Strand::Plus { "+" } else { "-" };
        wl(format_args!(
            "{seqid}\t{g_src}\tgene\t{g_lo}\t{g_hi}\t{g_score}\t{gst}\t.\tID={gid}"
        ))?;
        for tr in group {
            if !tr.modified && !tr.raw_lines.is_empty() {
                for raw in &tr.raw_lines {
                    wl(format_args!("{raw}"))?;
                }
                continue;
            }
            let ((t_lo, t_hi), st) = (tr.span(), if tr.strand == Strand::Plus { "+" } else { "-" });
            wl(format_args!(
                "{}\t{}\t{}\t{t_lo}\t{t_hi}\t{}\t{st}\t.\tID={};Parent={}",
                tr.seqid, tr.source, tr.tx_feature, tr.score, tr.tid, tr.gid
            ))?;
            let phases = compute_cds_phases(&tr.cds, tr.strand);
            for (kind, tag, spans, ph) in [
                ("exon", "exon", tr.exons.as_slice(), None),
                ("five_prime_UTR", "utr5", tr.utr5.as_slice(), None),
                ("CDS", "CDS", tr.cds.as_slice(), Some(phases.as_slice())),
                ("three_prime_UTR", "utr3", tr.utr3.as_slice(), None),
            ] {
                for (i, &(a, b)) in spans.iter().enumerate() {
                    let phase = ph.map_or(b'.', |p| b'0' + p[i]) as char;
                    wl(format_args!(
                        "{}\t{}\t{kind}\t{a}\t{b}\t.\t{st}\t{phase}\tID={}.{tag}.{};Parent={}",
                        tr.seqid,
                        tr.source,
                        tr.tid,
                        i + 1,
                        tr.tid
                    ))?;
                }
            }
        }
    }
    for line in extra
        .into_iter()
        .chain(ds.passthrough.iter().map(String::as_str))
    {
        wl(format_args!("{line}"))?;
    }
    Ok(())
}

pub fn write_gff3(path: &Path, ds: &Gff3) -> Result<(), String> {
    with_writer(path, |w, label| write_gff3_to(w, ds, label))
}
