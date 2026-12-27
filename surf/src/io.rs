use std::ffi::OsString;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use clap::Parser;

use crate::wavelet::WaveletConfig;

const IO_BUF: usize = 1 << 20;

fn is_gzip(path: &Path) -> bool {
    path.to_str().is_some_and(|s| s.ends_with(".gz"))
}

fn finish_gzip(child: Option<Child>, op: &str, ok: bool) -> io::Result<()> {
    if let Some(mut c) = child {
        if !ok {
            let _ = c.kill();
            let _ = c.wait();
        } else if !c.wait()?.success() {
            return Err(io::Error::other(format!("gzip {op} failed")));
        }
    }
    Ok(())
}

pub fn with_reader<T>(
    path: &Path,
    f: impl FnOnce(&mut dyn BufRead, &str) -> Result<T, String>,
) -> Result<T, String> {
    let label = path.display().to_string();
    let (mut reader, child): (Box<dyn BufRead>, Option<Child>) = if is_gzip(path) {
        let mut c = Command::new("gzip")
            .args(["-dc"])
            .arg(path)
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("{label}: {e}"))?;
        let out = c
            .stdout
            .take()
            .ok_or_else(|| format!("{label}: gzip pipe"))?;
        (Box::new(BufReader::with_capacity(IO_BUF, out)), Some(c))
    } else {
        let file = File::open(path).map_err(|e| format!("{label}: {e}"))?;
        (Box::new(BufReader::with_capacity(IO_BUF, file)), None)
    };
    let res = f(&mut *reader, &label);
    drop(reader);
    finish_gzip(child, "decompression", res.is_ok()).map_err(|e| format!("{label}: {e}"))?;
    res
}

pub fn with_writer(
    path: &Path,
    f: impl FnOnce(&mut dyn Write, &str) -> Result<(), String>,
) -> Result<(), String> {
    let label = path.display().to_string();
    let file = File::create(path).map_err(|e| format!("{label}: {e}"))?;
    let (mut writer, child): (Box<dyn Write>, Option<Child>) = if is_gzip(path) {
        let mut c = Command::new("gzip")
            .arg("-c")
            .stdin(Stdio::piped())
            .stdout(Stdio::from(file))
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("{label}: {e}"))?;
        let stdin = c
            .stdin
            .take()
            .ok_or_else(|| format!("{label}: gzip pipe"))?;
        (Box::new(BufWriter::with_capacity(IO_BUF, stdin)), Some(c))
    } else {
        (Box::new(BufWriter::with_capacity(IO_BUF, file)), None)
    };
    let res =
        f(&mut *writer, &label).and_then(|()| writer.flush().map_err(|e| format!("{label}: {e}")));
    drop(writer);
    finish_gzip(child, "compression", res.is_ok()).map_err(|e| format!("{label}: {e}"))?;
    res
}

#[derive(Parser, Debug)]
#[command(name = "surf", about = "Splice site annotator")]
struct RawCli {
    #[arg(long)]
    train: bool,
    fasta: PathBuf,
    #[arg(
        short = 'g',
        long,
        requires = "train",
        conflicts_with = "model",
        required_if_eq("train", "true")
    )]
    gff: Option<PathBuf>,
    #[arg(long, conflicts_with = "train", required_unless_present("train"))]
    model: Option<PathBuf>,
    #[arg(short = 'o', long)]
    output: Option<PathBuf>,
    #[arg(long, conflicts_with = "window")]
    scales: Option<String>,
    #[arg(short = 'w', long, conflicts_with = "scales")]
    window: Option<usize>,
    #[arg(long)]
    cycles: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WaveletOverrides {
    pub scales: Option<Vec<usize>>,
    pub cycles: Option<Vec<usize>>,
}

impl WaveletOverrides {
    pub fn apply_or_default(&self) -> Result<WaveletConfig, String> {
        let mut cfg = WaveletConfig::default_config();
        if let Some(s) = &self.scales {
            cfg.scales.clone_from(s);
        }
        if let Some(c) = &self.cycles {
            cfg.cycles.clone_from(c);
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn resolve_for_model(
        &self,
        model_cfg: Option<&WaveletConfig>,
    ) -> Result<WaveletConfig, String> {
        let Some(mc) = model_cfg else {
            return self.apply_or_default();
        };
        if self.scales.as_ref().is_some_and(|s| s != &mc.scales) {
            return Err("CLI --scales/-w does not match trained model scales".into());
        }
        if self.cycles.as_ref().is_some_and(|c| c != &mc.cycles) {
            return Err("CLI --cycles does not match trained model cycles".into());
        }
        mc.validate()?;
        Ok(mc.clone())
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
    raw.split(',')
        .map(|s| {
            s.trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid {name} value: '{}'", s.trim()))
        })
        .collect()
}

fn build_cli(raw: RawCli) -> Result<CliCommand, String> {
    let scales = match raw.scales {
        Some(s) => Some(parse_usize_list(&s, "scales")?),
        None => raw.window.map(|w| vec![w]),
    };
    let cycles = raw
        .cycles
        .map(|c| parse_usize_list(&c, "cycles"))
        .transpose()?;
    let overrides = WaveletOverrides { scales, cycles };
    let wavelet = overrides.apply_or_default()?;
    if raw.train {
        Ok(CliCommand::Train(TrainArgs {
            fasta: raw.fasta,
            gff: raw.gff.ok_or("argument --gff is required with --train")?,
            output: raw.output,
            wavelet,
        }))
    } else {
        Ok(CliCommand::Predict(PredictArgs {
            fasta: raw.fasta,
            model: raw
                .model
                .ok_or("argument --model is required for prediction")?,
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
    build_cli(RawCli::try_parse_from(iter).map_err(|e| e.to_string())?)
}

pub fn parse_cli() -> Result<CliCommand, String> {
    build_cli(RawCli::parse())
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
