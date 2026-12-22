use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use surf::gff3::parse_gff3;
use surf::io::write_bed;
use surf::seq::{TxSeqs, read_fasta};
use surf::splice::{predict_self, run_study};

fn default_output(gff: &Path) -> PathBuf {
    let name = gff.file_name().and_then(|s| s.to_str()).unwrap_or("output");
    let stem = [".gff3.gz", ".gff3", ".gff.gz", ".gff"]
        .iter()
        .find_map(|s| name.strip_suffix(s))
        .unwrap_or(name);
    gff.with_file_name(format!("{stem}.surf.bed"))
}

fn parse_args() -> Result<(PathBuf, PathBuf, Option<PathBuf>), String> {
    let (mut pos, mut output, mut study, mut it) = (Vec::new(), None, false, env::args().skip(1));
    while let Some(arg) = it.next() {
        let (flag, val) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with('-') => (k, Some(v.to_owned())),
            _ => (arg.as_str(), None),
        };
        match flag {
            "-o" | "--output" => {
                output = Some(PathBuf::from(
                    val.or_else(|| it.next())
                        .ok_or_else(|| format!("argument {flag}: expected one argument"))?,
                ));
            }
            "-s" | "--study" if val.is_none() => study = true,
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
    let (gff3, fasta) = (pos.remove(0), pos.remove(0));
    let out = (!study).then(|| output.unwrap_or_else(|| default_output(&gff3)));
    Ok((gff3, fasta, out))
}

fn main() -> ExitCode {
    let (gff3, fasta, out) = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let res = (|| -> Result<(), String> {
        let genome = read_fasta(&fasta)?;
        let txs = parse_gff3(&gff3)?;
        if let Some(tr) = txs.iter().find(|tr| !genome.contains_key(&tr.seqid)) {
            return Err(format!("seqid '{}' is absent from FASTA", tr.seqid));
        }
        let tx_seqs = TxSeqs::new(&genome);
        match out.as_deref() {
            Some(path) => write_bed(path, &predict_self(&txs, &tx_seqs)),
            None => {
                println!("{}", run_study(&txs, &tx_seqs));
                Ok(())
            }
        }
    })();
    if let Err(e) = res {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
