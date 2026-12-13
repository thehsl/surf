use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use eframe::egui;
use waveread::app::{LaunchConfig, WaveReadApp};

fn parse_args() -> Result<LaunchConfig, String> {
    let mut fasta: Option<PathBuf> = None;
    let mut gff3: Option<PathBuf> = None;
    let mut locus: Option<String> = None;

    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v.to_owned())),
            _ => (arg.as_str(), None),
        };
        let next_val = |flag: &str, inline: Option<String>, it: &mut std::iter::Skip<env::Args>| {
            inline
                .or_else(|| it.next())
                .ok_or_else(|| format!("argument {flag}: expected one argument"))
        };
        match flag {
            "--fasta" | "-f" => fasta = Some(PathBuf::from(next_val(flag, inline_val, &mut it)?)),
            "--gff3" | "--gff" | "-g" => {
                gff3 = Some(PathBuf::from(next_val(flag, inline_val, &mut it)?))
            }
            "--locus" | "-l" => locus = Some(next_val(flag, inline_val, &mut it)?),
            "--help" | "-h" => {
                println!(
                    "waveread — Genomic Haar DWT Viewer (egui)\n\n\
                     Usage: waveread [--fasta FILE] [--gff3 FILE] [--locus CHR:START-END]\n\n\
                     Options:\n\
                       -f, --fasta FILE     Input FASTA genome (.fa/.fasta/.gz)\n\
                       -g, --gff3 FILE      Input GFF3 gene annotation (.gff3/.gff/.gz)\n\
                       -l, --locus LOCUS    Initial region or Gene ID (e.g. Chr5:14000-18000)\n\
                       -h, --help           Show this help message"
                );
                std::process::exit(0);
            }
            _ => return Err(format!("unrecognized argument: {arg}")),
        }
    }

    Ok(LaunchConfig { fasta, gff3, locus })
}

fn main() -> ExitCode {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::from(2);
        }
    };

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("WaveRead — Genomic Haar DWT Viewer")
            .with_inner_size([1360.0, 820.0])
            .with_min_inner_size([800.0, 520.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };

    if let Err(err) = eframe::run_native(
        "WaveRead",
        options,
        Box::new(|cc| Ok(Box::new(WaveReadApp::new(cc, cfg)))),
    ) {
        eprintln!("failed to launch waveread: {err}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}
