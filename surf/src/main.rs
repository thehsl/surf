use std::process::ExitCode;

use surf::io::{default_output, parse_cli};
use surf::splice::refine_gff3;

fn main() -> ExitCode {
    let cli = match parse_cli(
        "-v",
        "--verbose",
        "usage: surf <input.fasta> <input.gff3> [-o <out>] [-v] [-w <n[,n,...]>] [-m <MK|WS|RY|ortho>] [-b <float>]",
    ) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };
    let out_path = cli
        .output
        .unwrap_or_else(|| default_output(&cli.gff3, ".surf.gff3"));
    match refine_gff3(
        &cli.fasta,
        &cli.gff3,
        &out_path,
        &cli.wavelet,
        cli.seed_bonus,
    ) {
        Ok(s) => {
            if cli.flag {
                eprintln!(
                    "tx={} clean={} introns={} pass={} repaired={} boundaries={}",
                    s.total_tx,
                    s.clean_tx,
                    s.clean_introns,
                    s.passed_through,
                    s.repaired_tx,
                    s.boundaries_shifted
                );
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
