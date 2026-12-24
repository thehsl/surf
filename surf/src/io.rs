use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use crate::gff3::Span;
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
    pub fasta: PathBuf,
    pub gff3: PathBuf,
    pub output: Option<PathBuf>,
    pub flag: bool,
    pub wavelet: WaveletConfig,
    pub seed_bonus: f64,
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
    let (mut pos, mut output, mut flag_on, mut sizes, mut mapping, mut seed_bonus, mut args) = (
        Vec::new(),
        None,
        false,
        None,
        None,
        0.0,
        env::args().skip(1),
    );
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
            "-b" | "--seed-bonus" => {
                let raw = need_val(&mut args, flag, val)?;
                let v = raw
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| format!("invalid seed bonus: '{raw}'"))?;
                if !v.is_finite() {
                    return Err(format!("invalid seed bonus: '{raw}'"));
                }
                seed_bonus = v;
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
        fasta: pos.remove(0),
        gff3: pos.remove(0),
        output,
        flag: flag_on,
        wavelet,
        seed_bonus,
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
