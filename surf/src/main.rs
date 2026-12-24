use std::process::ExitCode;

use surf::gff3::parse_gff3;
use surf::io::{default_output, parse_cli, write_gff3};
use surf::seq::{StrandSeqs, read_fasta};
use surf::splice::refine_dataset;

fn main() -> ExitCode {
    let cli = match parse_cli(
        "-v",
        "--verbose",
        "usage: surf <input.gff3> <input.fasta> [-o <out>] [-v] [-w <n[,n,...]>] [-m <MK|WS|RY|ortho>]",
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
    let result = (|| -> Result<(), String> {
        let genome = read_fasta(&cli.fasta)?;
        let strand_seqs = StrandSeqs::new(&genome);
        let mut ds = parse_gff3(&cli.gff3)?;
        if let Some(tr) = ds.txs.iter().find(|tr| !genome.contains_key(&tr.seqid)) {
            return Err(format!("seqid '{}' is absent from FASTA", tr.seqid));
        }
        let s = refine_dataset(&mut ds, &strand_seqs, &cli.wavelet);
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
        write_gff3(&out_path, &ds)
    })();
    if let Err(err) = result {
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
