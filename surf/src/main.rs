use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use surf::gff3::parse_gff3_dataset;
use surf::io::{default_output, write_gff3};
use surf::seq::{StrandSeqs, read_fasta};
use surf::splice::refine_dataset;

fn fmt_motif(idx: usize) -> String {
    const B: [u8; 4] = *b"ACGT";
    format!("{}{}", B[(idx >> 2) & 3] as char, B[idx & 3] as char)
}

fn fmt_pairs(pairs: &[(usize, usize)]) -> String {
    pairs
        .iter()
        .map(|&(d, a)| format!("{}-{}", fmt_motif(d), fmt_motif(a)))
        .collect::<Vec<_>>()
        .join(",")
}

fn parse_args() -> Result<(PathBuf, PathBuf, PathBuf, bool), String> {
    let (mut positional, mut output, mut verbose, mut args) =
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
            "-v" | "--verbose" if value.is_none() => verbose = true,
            "-v" | "--verbose" => {
                return Err(format!("argument {flag}: does not take a value"));
            }
            _ if arg.starts_with('-') => return Err(format!("unrecognized arguments: {arg}")),
            _ => positional.push(PathBuf::from(arg)),
        }
    }
    if positional.len() != 2 {
        return Err("usage: surf <input.gff3> <input.fasta> [-o <out>] [-v]".into());
    }
    let (gff3_path, fasta_path) = (positional.remove(0), positional.remove(0));
    let out_path = output.unwrap_or_else(|| default_output(&gff3_path, ".surf.gff3"));
    Ok((gff3_path, fasta_path, out_path, verbose))
}

fn main() -> ExitCode {
    let (gff3_path, fasta_path, out_path, verbose) = match parse_args() {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };
    let result = (|| -> Result<(), String> {
        let genome = read_fasta(&fasta_path)?;
        let strand_seqs = StrandSeqs::new(&genome);
        let mut dataset = parse_gff3_dataset(&gff3_path)?;
        if let Some(tr) = dataset
            .txs
            .iter()
            .find(|tr| !genome.contains_key(&tr.seqid))
        {
            return Err(format!("seqid '{}' is absent from FASTA", tr.seqid));
        }
        let stats = refine_dataset(&mut dataset, &strand_seqs);
        if verbose {
            eprintln!(
                "tx={} clean={} introns={} pass={} repaired={} boundaries={} pruned={} motifs_ok=[{}] motifs_rej=[{}]",
                stats.total_tx,
                stats.clean_tx,
                stats.clean_introns,
                stats.passed_through,
                stats.repaired_tx,
                stats.boundaries_shifted,
                stats.pruned_tx,
                fmt_pairs(&stats.accepted_motifs),
                fmt_pairs(&stats.rejected_motifs),
            );
        }
        write_gff3(&out_path, &dataset)
    })();
    if let Err(err) = result {
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
