use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use surf::bed::write_bed;
use surf::eval::format_eval_report;
use surf::gff3::parse_gff3;
use surf::seq::{TxSeqs, read_fasta};
use surf::splice::{predict_self, run_study};

enum Mode {
    Output(PathBuf),
    Study,
}

struct Args {
    gff3: PathBuf,
    fasta: PathBuf,
    mode: Mode,
}

fn default_output(gff_path: &Path) -> PathBuf {
    let name = gff_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let stem = [".gff3.gz", ".gff3", ".gff.gz", ".gff"]
        .iter()
        .find_map(|s| name.strip_suffix(s))
        .unwrap_or(name);
    gff_path.with_file_name(format!("{stem}.surf.bed"))
}

fn parse_args_from<I: IntoIterator<Item = String>>(iter: I) -> Result<Args, String> {
    let mut pos = Vec::new();
    let mut output = None;
    let mut study = false;

    let mut it = iter.into_iter();
    while let Some(arg) = it.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with('-') => (k, Some(v.to_owned())),
            _ => (arg.as_str(), None),
        };
        match flag {
            "-o" | "--output" => {
                let v = inline
                    .or_else(|| it.next())
                    .ok_or_else(|| format!("argument {flag}: expected one argument"))?;
                output = Some(PathBuf::from(v));
            }
            "-s" | "--study" if inline.is_none() => study = true,
            "-s" | "--study" => return Err(format!("argument {flag}: does not take a value")),
            _ if arg.starts_with('-') => return Err(format!("unrecognized arguments: {arg}")),
            _ => pos.push(PathBuf::from(arg)),
        }
    }

    if pos.len() != 2 {
        return Err("usage: surf <input.gff3> <input.fasta> [-o <output.surf.bed> | -s]".into());
    }
    if study && output.is_some() {
        return Err("cannot combine -o/--output with -s/--study".into());
    }

    let gff3 = pos.remove(0);
    let fasta = pos.remove(0);
    let mode = if study {
        Mode::Study
    } else {
        Mode::Output(output.unwrap_or_else(|| default_output(&gff3)))
    };
    Ok(Args { gff3, fasta, mode })
}

fn run(args: &Args) -> Result<(), String> {
    let genome = read_fasta(&args.fasta)?;
    let transcripts = parse_gff3(&args.gff3)?;
    for tr in &transcripts {
        if !genome.contains(&tr.seqid) {
            return Err(format!("seqid '{}' is absent from FASTA", tr.seqid));
        }
    }
    let tx_seqs = TxSeqs::new(&genome);

    match &args.mode {
        Mode::Output(out_path) => {
            let predicted = predict_self(&transcripts, &tx_seqs);
            write_bed(out_path, &predicted)?;
        }
        Mode::Study => {
            let report = run_study(&transcripts, &tx_seqs);
            println!("{}", format_eval_report(&report));
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args_from(env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = run(&args) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
