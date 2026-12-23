use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};

use rayon::prelude::*;

use crate::gff3::Transcript;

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
