use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use crate::mapping::MappingMode;
use crate::wavelet::{WaveletConfig, WindowFn};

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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliArgs {
    pub fasta: PathBuf,
    pub output: Option<PathBuf>,
    pub wavelet: WaveletConfig,
    pub verbose: bool,
}

fn parse_scales(raw: &str) -> Result<Vec<usize>, String> {
    let mut scales = Vec::new();
    for item in raw.split(',') {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            return Err(format!("invalid scales: '{raw}'"));
        }
        let val = trimmed
            .parse::<usize>()
            .map_err(|_| format!("invalid scale size: '{trimmed}'"))?;
        scales.push(val);
    }
    Ok(scales)
}

pub fn parse_cli_from<I, S>(iter: I, usage: &str) -> Result<CliArgs, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut args = iter.into_iter().map(Into::into);
    let mut pos = Vec::new();
    let mut output = None;
    let mut wavelet = WaveletConfig::default();
    let mut hop_override: Option<usize> = None;
    let mut verbose = false;

    let need_val = |args: &mut dyn Iterator<Item = String>, flag: &str, val: Option<String>| {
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
            "-w" | "--window" => {
                let raw = need_val(&mut args, flag, val)?;
                let w = raw
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("invalid window size: '{raw}'"))?;
                wavelet.scales = vec![w];
            }
            "--scales" => {
                let raw = need_val(&mut args, flag, val)?;
                wavelet.scales = parse_scales(&raw)?;
            }
            "--hop" => {
                let raw = need_val(&mut args, flag, val)?;
                hop_override = Some(
                    raw.trim()
                        .parse::<usize>()
                        .map_err(|_| format!("invalid hop size: '{raw}'"))?,
                );
            }
            "--window-fn" => {
                let raw = need_val(&mut args, flag, val)?;
                wavelet.window_fn = WindowFn::parse(&raw).ok_or_else(|| {
                    format!("invalid window function '{raw}' (expected boxcar or hann)")
                })?;
            }
            "-m" | "--mapping" => {
                let raw = need_val(&mut args, flag, val)?;
                wavelet.mapping = MappingMode::parse(&raw).ok_or_else(|| {
                    format!("invalid mapping '{raw}' (expected MK, WS, RY, or all)")
                })?;
            }
            "-v" | "--verbose" if val.is_none() => verbose = true,
            "-v" | "--verbose" => {
                return Err(format!("argument {flag}: does not take a value"));
            }
            _ if arg.starts_with('-') => return Err(format!("unrecognized arguments: {arg}")),
            _ => pos.push(PathBuf::from(arg)),
        }
    }
    if pos.len() != 1 {
        return Err(usage.into());
    }
    wavelet.hop = hop_override.unwrap_or(wavelet.max_window() / 2);
    wavelet.validate()?;
    Ok(CliArgs {
        fasta: pos.remove(0),
        output,
        wavelet,
        verbose,
    })
}

pub fn parse_cli(usage: &str) -> Result<CliArgs, String> {
    parse_cli_from(env::args().skip(1), usage)
}

pub fn default_output(fasta_path: &Path, suffix: &str) -> PathBuf {
    let name = fasta_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let stem = [".fasta.gz", ".fna.gz", ".fa.gz", ".fasta", ".fna", ".fa"]
        .iter()
        .find_map(|s| name.strip_suffix(s))
        .unwrap_or(name);
    fasta_path.with_file_name(format!("{stem}{suffix}"))
}
