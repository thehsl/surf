use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use surfboard::annotate::build_output_records;
use surfboard::chains::resolve_transcripts;
use surfboard::gff3::{parse_gff3, write_gff3};
use surfboard::seq::{build_tx_seqs, read_fasta};
use surfboard::sites::{build_candidates_min, extract_seed_info};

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
        .find_map(|s| name.strip_suffix(s))
        .unwrap_or(name);
    seed_path.with_file_name(format!("{stem}.polished.gff3"))
}

fn parse_args() -> Result<Args, String> {
    let (mut fasta, mut seed_gff3, mut output, mut target) = (None, None, None, None);
    let mut workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let (mut predict_as, mut as_min_score) = (false, 0.0f64);

    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v.to_owned())),
            _ => (arg.as_str(), None),
        };
        let mut val = || {
            inline
                .clone()
                .or_else(|| it.next())
                .ok_or_else(|| format!("argument {flag}: expected one argument"))
        };
        match flag {
            "--fasta" => fasta = Some(PathBuf::from(val()?)),
            "--seed-gff3" => seed_gff3 = Some(PathBuf::from(val()?)),
            "--output" => output = Some(PathBuf::from(val()?)),
            "--target" => target = Some(PathBuf::from(val()?)),
            "--workers" => {
                let raw = val()?;
                workers = raw
                    .parse()
                    .map_err(|_| format!("argument --workers: invalid integer value: '{raw}'"))?;
                if workers == 0 {
                    return Err("argument --workers: must be >= 1".into());
                }
            }
            "--as" if inline.is_none() => predict_as = true,
            "--as" => return Err("argument --as: does not take a value".into()),
            "--as-min-score" => {
                let raw = val()?;
                as_min_score = raw.parse().map_err(|_| {
                    format!("argument --as-min-score: invalid float value: '{raw}'")
                })?;
                if !as_min_score.is_finite() {
                    return Err("argument --as-min-score: must be finite".into());
                }
            }
            _ => return Err(format!("unrecognized arguments: {arg}")),
        }
    }

    let fasta = fasta.ok_or("the following arguments are required: --fasta")?;
    let seed_gff3 = seed_gff3.ok_or("the following arguments are required: --seed-gff3")?;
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
    for tr in &transcripts {
        if !genome.contains(&tr.seqid) {
            return Err(format!("seed seqid '{}' is absent from FASTA", tr.seqid));
        }
    }
    let tx_seqs = build_tx_seqs(&genome);
    let (seed_sites, valid_pairs, merged_by_ss) = extract_seed_info(&transcripts, &tx_seqs);
    let min_post = if args.predict_as {
        args.as_min_score.min(0.0)
    } else {
        0.0
    };
    let candidates = build_candidates_min(&genome, &tx_seqs, &seed_sites, &merged_by_ss, min_post);
    let resolved = resolve_transcripts(
        &transcripts,
        &candidates,
        &valid_pairs,
        &tx_seqs,
        args.predict_as,
        args.as_min_score,
    );
    write_gff3(
        &args.output,
        &build_output_records(&resolved),
        &genome.sequence_regions(),
    )?;

    if let Some(target) = &args.target {
        let st = Command::new("python3")
            .args(["-m", "accuracy", "-r"])
            .arg(target)
            .arg("-q")
            .arg(&args.output)
            .arg("-s")
            .arg(&args.seed_gff3)
            .arg("--protein-coding-only")
            .status()
            .map_err(|e| format!("failed to run accuracy evaluation: {e}"))?;
        if !st.success() {
            return Err(format!("accuracy evaluation failed with status {st}"));
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match parse_args() {
        Ok(a) => match run(&a) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(1)
            }
        },
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(2)
        }
    }
}
