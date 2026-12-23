use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use surf::gff3::parse_gff3;
use surf::io::{default_output, write_bed};
use surf::seq::{StrandSeqs, read_fasta};
use surf::splice::{predict_self, run_study};

enum RunMode {
    Bed(PathBuf),
    Study,
}

fn parse_args() -> Result<(PathBuf, PathBuf, RunMode), String> {
    let (mut positional, mut output, mut study, mut args) =
        (Vec::new(), None, false, env::args().skip(1));
    while let Some(arg) = args.next() {
        let (flag, value) = match arg.split_once('=') {
            Some((key, val)) if key.starts_with('-') => (key, Some(val.to_owned())),
            _ => (arg.as_str(), None),
        };
        match flag {
            "-o" | "--output" => {
                output =
                    Some(PathBuf::from(value.or_else(|| args.next()).ok_or_else(
                        || format!("argument {flag}: expected one argument"),
                    )?));
            }
            "-s" | "--study" if value.is_none() => study = true,
            "-s" | "--study" => {
                return Err(format!("argument {flag}: does not take a value"));
            }
            _ if arg.starts_with('-') => return Err(format!("unrecognized arguments: {arg}")),
            _ => positional.push(PathBuf::from(arg)),
        }
    }
    if positional.len() != 2 {
        return Err("usage: surf-study <input.gff3> <input.fasta> [-o <out> | -s]".into());
    }
    if study && output.is_some() {
        return Err("cannot combine -s/--study with -o/--output".into());
    }
    let (gff3_path, fasta_path) = (positional.remove(0), positional.remove(0));
    let mode = if study {
        RunMode::Study
    } else {
        RunMode::Bed(output.unwrap_or_else(|| default_output(&gff3_path, ".study.bed")))
    };
    Ok((gff3_path, fasta_path, mode))
}

fn main() -> ExitCode {
    let (gff3_path, fasta_path, mode) = match parse_args() {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };
    let result = (|| -> Result<(), String> {
        let genome = read_fasta(&fasta_path)?;
        let strand_seqs = StrandSeqs::new(&genome);
        let transcripts = parse_gff3(&gff3_path)?;
        if let Some(tr) = transcripts
            .iter()
            .find(|tr| !genome.contains_key(&tr.seqid))
        {
            return Err(format!("seqid '{}' is absent from FASTA", tr.seqid));
        }
        match mode {
            RunMode::Bed(path) => write_bed(&path, &predict_self(&transcripts, &strand_seqs)),
            RunMode::Study => {
                println!("{}", run_study(&transcripts, &strand_seqs));
                Ok(())
            }
        }
    })();
    if let Err(err) = result {
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
