use std::ffi::OsString;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use clap::Parser;

use crate::mapping::ComplexMapping;
use crate::wavelet::WaveletConfig;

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

    pub fn with_reader<T>(
        path: &Path,
        f: impl FnOnce(&mut dyn BufRead, &str) -> Result<T, String>,
    ) -> Result<T, String> {
        let label = path.display().to_string();
        let mut reader = Self::open(path).map_err(|e| format!("{label}: {e}"))?;
        let out = f(reader.reader(), &label)?;
        reader.finish().map_err(|e| format!("{label}: {e}"))?;
        Ok(out)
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

    pub fn with_writer(
        path: &Path,
        f: impl FnOnce(&mut dyn Write, &str) -> Result<(), String>,
    ) -> Result<(), String> {
        let label = path.display().to_string();
        let mut writer = Self::create(path).map_err(|e| format!("{label}: {e}"))?;
        f(writer.writer(), &label)?;
        writer.finish().map_err(|e| format!("{label}: {e}"))
    }
}

#[derive(Parser, Debug)]
#[command(name = "surf", about = "Splice site annotator")]
struct RawCli {
    #[arg(long)]
    train: bool,

    fasta: PathBuf,

    #[arg(
        short = 'g',
        long = "gff",
        requires = "train",
        required_if_eq("train", "true")
    )]
    gff: Option<PathBuf>,

    #[arg(
        long = "model",
        conflicts_with = "train",
        required_unless_present("train")
    )]
    model: Option<PathBuf>,

    #[arg(short = 'o', long = "output")]
    output: Option<PathBuf>,

    #[arg(long = "scales", conflicts_with = "window")]
    scales: Option<String>,

    #[arg(short = 'w', long = "window", conflicts_with = "scales")]
    window: Option<usize>,

    #[arg(long = "cycles")]
    cycles: Option<String>,

    #[arg(short = 'm', long = "mapping")]
    mapping: Option<String>,

    #[arg(long = "receive")]
    receive: Option<usize>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WaveletOverrides {
    pub scales: Option<Vec<usize>>,
    pub cycles: Option<Vec<usize>>,
    pub mapping: Option<ComplexMapping>,
    pub receive: Option<usize>,
}

impl WaveletOverrides {
    pub fn apply_or_default(&self) -> Result<WaveletConfig, String> {
        let mut cfg = WaveletConfig::default();
        if let Some(ref s) = self.scales {
            cfg.scales.clone_from(s);
        }
        if let Some(ref c) = self.cycles {
            cfg.cycles.clone_from(c);
        }
        if let Some(m) = self.mapping {
            cfg.mapping = m;
        }
        if let Some(r) = self.receive {
            cfg.receive = r;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn resolve_for_model(
        &self,
        model_cfg: Option<&WaveletConfig>,
    ) -> Result<WaveletConfig, String> {
        match model_cfg {
            Some(mc) => {
                if let Some(ref s) = self.scales
                    && s != &mc.scales
                {
                    return Err("CLI --scales/-w does not match trained model scales".into());
                }
                if let Some(ref c) = self.cycles
                    && c != &mc.cycles
                {
                    return Err("CLI --cycles does not match trained model cycles".into());
                }
                if let Some(m) = self.mapping
                    && m != mc.mapping
                {
                    return Err("CLI --mapping does not match trained model mapping".into());
                }
                if let Some(r) = self.receive
                    && r != mc.receive
                {
                    return Err("CLI --receive does not match trained model receive".into());
                }
                let cfg = mc.clone();
                cfg.validate()?;
                Ok(cfg)
            }
            None => self.apply_or_default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainArgs {
    pub fasta: PathBuf,
    pub gff: PathBuf,
    pub output: Option<PathBuf>,
    pub wavelet: WaveletConfig,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PredictArgs {
    pub fasta: PathBuf,
    pub model: PathBuf,
    pub output: Option<PathBuf>,
    pub overrides: WaveletOverrides,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliCommand {
    Train(TrainArgs),
    Predict(PredictArgs),
}

fn parse_usize_list(raw: &str, name: &str) -> Result<Vec<usize>, String> {
    let mut vals = Vec::new();
    for item in raw.split(',') {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            return Err(format!("invalid {name}: '{raw}'"));
        }
        let val = trimmed
            .parse::<usize>()
            .map_err(|_| format!("invalid {name} value: '{trimmed}'"))?;
        vals.push(val);
    }
    Ok(vals)
}

fn build_cli_command(raw: RawCli) -> Result<CliCommand, String> {
    let scales = if let Some(scales_raw) = raw.scales {
        Some(parse_usize_list(&scales_raw, "scales")?)
    } else {
        raw.window.map(|w| vec![w])
    };
    let cycles = match raw.cycles {
        Some(cycles_raw) => Some(parse_usize_list(&cycles_raw, "cycles")?),
        None => None,
    };
    let mapping = match raw.mapping {
        Some(ref m_raw) => Some(
            ComplexMapping::parse(m_raw)
                .ok_or_else(|| format!("invalid mapping '{}' (expected MK, WS, or RY)", m_raw))?,
        ),
        None => None,
    };
    let overrides = WaveletOverrides {
        scales,
        cycles,
        mapping,
        receive: raw.receive,
    };
    let validated_wavelet = overrides.apply_or_default()?;

    if raw.train {
        let gff = raw
            .gff
            .ok_or_else(|| "argument --gff is required with --train".to_owned())?;
        Ok(CliCommand::Train(TrainArgs {
            fasta: raw.fasta,
            gff,
            output: raw.output,
            wavelet: validated_wavelet,
        }))
    } else {
        if raw.gff.is_some() {
            return Err("argument --gff requires --train".into());
        }
        let model = raw
            .model
            .ok_or_else(|| "argument --model is required for prediction".to_owned())?;
        Ok(CliCommand::Predict(PredictArgs {
            fasta: raw.fasta,
            model,
            output: raw.output,
            overrides,
        }))
    }
}

pub fn parse_cli_from<I, T>(iter: I) -> Result<CliCommand, String>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let raw = RawCli::try_parse_from(iter).map_err(|e| e.to_string())?;
    build_cli_command(raw)
}

pub fn parse_cli() -> Result<CliCommand, String> {
    build_cli_command(RawCli::parse())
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
