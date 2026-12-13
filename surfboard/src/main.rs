use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use surfboard::annotate::build_output_records;
use surfboard::chains::{correct_transcripts, predict_alternative_splicing};
use surfboard::gff3::{parse_gff3, write_gff3};
use surfboard::seq::{build_tx_seqs, read_fasta};
use surfboard::sites::{build_candidates, extract_seed_info};

struct Args {
    fasta: PathBuf,
    seed_gff3: PathBuf,
    output: PathBuf,
    target: Option<PathBuf>,
    workers: usize,
    predict_as: bool,
    as_min_score: f64,
}

fn default_output(seed_path: &Path) -> PathBuf {
    let name = seed_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let stem = [".gff3.gz", ".gff3", ".gff.gz", ".gff"]
        .iter()
        .find_map(|suffix| name.strip_suffix(suffix))
        .unwrap_or(name);
    seed_path.with_file_name(format!("{stem}.polished.gff3"))
}

fn parse_args() -> Result<Args, String> {
    let mut fasta: Option<PathBuf> = None;
    let mut seed_gff3: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut target: Option<PathBuf> = None;
    let mut workers: usize = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut predict_as = false;
    let mut as_min_score: f64 = 0.0;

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
            "--fasta" => fasta = Some(PathBuf::from(next_val(flag, inline_val, &mut it)?)),
            "--seed-gff3" => seed_gff3 = Some(PathBuf::from(next_val(flag, inline_val, &mut it)?)),
            "--output" => output = Some(PathBuf::from(next_val(flag, inline_val, &mut it)?)),
            "--target" => target = Some(PathBuf::from(next_val(flag, inline_val, &mut it)?)),
            "--workers" => {
                let raw = next_val(flag, inline_val, &mut it)?;
                workers = raw
                    .parse::<usize>()
                    .map_err(|_| format!("argument --workers: invalid integer value: '{raw}'"))?;
                if workers == 0 {
                    return Err("argument --workers: must be >= 1".to_owned());
                }
            }
            "--as" => {
                if inline_val.is_some() {
                    return Err("argument --as: does not take a value".to_owned());
                }
                predict_as = true;
            }
            "--as-min-score" => {
                let raw = next_val(flag, inline_val, &mut it)?;
                as_min_score = raw.parse::<f64>().map_err(|_| {
                    format!("argument --as-min-score: invalid float value: '{raw}'")
                })?;
                if !as_min_score.is_finite() {
                    return Err("argument --as-min-score: must be finite".to_owned());
                }
            }
            _ => return Err(format!("unrecognized arguments: {arg}")),
        }
    }

    let fasta = fasta.ok_or_else(|| "the following arguments are required: --fasta".to_owned())?;
    let seed_gff3 =
        seed_gff3.ok_or_else(|| "the following arguments are required: --seed-gff3".to_owned())?;
    let output = output.unwrap_or_else(|| default_output(&seed_gff3));
    Ok(Args {
        fasta,
        seed_gff3,
        output,
        target,
        workers,
        predict_as,
        as_min_score,
    })
}

fn run(args: &Args) -> Result<(), String> {
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(args.workers)
        .build_global();

    let genome = read_fasta(&args.fasta)?;
    let transcripts = parse_gff3(&args.seed_gff3)?;
    for transcript in &transcripts {
        if !genome.contains(&transcript.seqid) {
            return Err(format!(
                "seed seqid '{}' is absent from FASTA",
                transcript.seqid
            ));
        }
    }
    let tx_seqs = build_tx_seqs(&genome);
    let (seed_sites, valid_pairs, merged_by_ss) = extract_seed_info(&transcripts, &tx_seqs);
    let candidates = build_candidates(&genome, &tx_seqs, &seed_sites, &merged_by_ss);
    let corrected = correct_transcripts(&transcripts, &candidates, &valid_pairs, &tx_seqs);
    let final_transcripts = if args.predict_as {
        predict_alternative_splicing(
            &corrected,
            &candidates,
            &valid_pairs,
            &tx_seqs,
            args.as_min_score,
        )
    } else {
        corrected
    };
    let records = build_output_records(&final_transcripts);
    let regions = genome.sequence_regions();
    write_gff3(&args.output, &records, &regions)?;

    if let Some(target) = &args.target {
        let status = Command::new("python3")
            .args(["-m", "accuracy", "-r"])
            .arg(target)
            .arg("-q")
            .arg(&args.output)
            .arg("-s")
            .arg(&args.seed_gff3)
            .arg("--protein-coding-only")
            .status()
            .map_err(|e| format!("failed to run accuracy evaluation: {e}"))?;
        if !status.success() {
            return Err(format!("accuracy evaluation failed with status {status}"));
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::from(2);
        }
    };
    if let Err(err) = run(&args) {
        eprintln!("error: {err}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}
