use std::process::ExitCode;

use surf::gff3::parse_gff3;
use surf::io::{default_output, parse_cli, write_gff3};
use surf::seq::{StrandSeqs, read_fasta};
use surf::splice::refine_dataset;

fn main() -> ExitCode {
    let (gff3_path, fasta_path, output, verbose) = match parse_cli(
        "-v",
        "--verbose",
        "usage: surf <input.gff3> <input.fasta> [-o <out>] [-v]",
    ) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };
    let out_path = output.unwrap_or_else(|| default_output(&gff3_path, ".surf.gff3"));
    let result = (|| -> Result<(), String> {
        let genome = read_fasta(&fasta_path)?;
        let strand_seqs = StrandSeqs::new(&genome);
        let mut ds = parse_gff3(&gff3_path)?;
        if let Some(tr) = ds.txs.iter().find(|tr| !genome.contains_key(&tr.seqid)) {
            return Err(format!("seqid '{}' is absent from FASTA", tr.seqid));
        }
        let s = refine_dataset(&mut ds, &strand_seqs);
        if verbose {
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
        write_gff3(&out_path, &ds)
    })();
    if let Err(err) = result {
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
