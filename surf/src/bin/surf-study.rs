use std::process::ExitCode;

use surf::gff3::parse_gff3;
use surf::io::{default_output, parse_cli, write_bed};
use surf::seq::{StrandSeqs, read_fasta};
use surf::splice::{predict_self, run_study};

fn main() -> ExitCode {
    let (gff3_path, fasta_path, output, study) = match parse_cli(
        "-s",
        "--study",
        "usage: surf-study <input.gff3> <input.fasta> [-o <out> | -s]",
    ) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };
    if study && output.is_some() {
        eprintln!("error: cannot combine -s/--study with -o/--output");
        return ExitCode::from(2);
    }
    let result = (|| -> Result<(), String> {
        let genome = read_fasta(&fasta_path)?;
        let strand_seqs = StrandSeqs::new(&genome);
        let ds = parse_gff3(&gff3_path)?;
        if let Some(tr) = ds.txs.iter().find(|tr| !genome.contains_key(&tr.seqid)) {
            return Err(format!("seqid '{}' is absent from FASTA", tr.seqid));
        }
        if study {
            println!("{}", run_study(&ds.txs, &strand_seqs));
            Ok(())
        } else {
            let out = output.unwrap_or_else(|| default_output(&gff3_path, ".study.bed"));
            write_bed(&out, &predict_self(&ds.txs, &strand_seqs))
        }
    })();
    if let Err(err) = result {
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
