use std::process::ExitCode;

use surf::annotate::{ModelStore as _, SpliceTrainer, TrainingContig};
use surf::bed::write_bed;
use surf::gff3::{SiteLabels, read_splice_sites};
use surf::io::{CliCommand, default_output, parse_cli};
use surf::mlp::{ModelStore, Trainer};
use surf::seq::{Strand, read_fasta};
use surf::wavelet::new_extractor;

fn run(cmd: CliCommand) -> Result<(), (ExitCode, String)> {
    let store = ModelStore;
    match cmd {
        CliCommand::Train(args) => {
            let ext = new_extractor(args.wavelet).map_err(|e| (ExitCode::from(2), e))?;
            let genome = read_fasta(&args.fasta).map_err(|e| (ExitCode::FAILURE, e))?;
            let labels = read_splice_sites(&args.gff).map_err(|e| (ExitCode::FAILURE, e))?;
            let mut seqids: Vec<&String> = genome.keys().collect();
            seqids.sort_unstable();
            let empty = SiteLabels::default();
            let mut contigs = Vec::with_capacity(seqids.len() * 2);
            for seqid in seqids {
                let seq = &genome[seqid];
                for strand in [Strand::Plus, Strand::Minus] {
                    contigs.push(TrainingContig {
                        seqid,
                        seq,
                        strand,
                        labels: labels.get(&(seqid.clone(), strand)).unwrap_or(&empty),
                    });
                }
            }
            let model = Trainer.train(&contigs, &ext);
            let out = args
                .output
                .unwrap_or_else(|| default_output(&args.fasta, ".surf.model"));
            store
                .save(model.as_ref(), &out)
                .map_err(|e| (ExitCode::FAILURE, e))
        }
        CliCommand::Predict(args) => {
            let model = store
                .load(&args.model)
                .map_err(|e| (ExitCode::FAILURE, e))?;
            let cfg = args
                .overrides
                .resolve_for_model(model.wavelet_config())
                .map_err(|e| (ExitCode::from(2), e))?;
            let ext = new_extractor(cfg).map_err(|e| (ExitCode::from(2), e))?;
            let genome = read_fasta(&args.fasta).map_err(|e| (ExitCode::FAILURE, e))?;
            let mut seqids: Vec<&String> = genome.keys().collect();
            seqids.sort_unstable();
            let mut sites = Vec::new();
            for seqid in seqids {
                let seq = &genome[seqid];
                for strand in [Strand::Plus, Strand::Minus] {
                    sites.extend(model.predict_strand(seqid, seq, strand, &ext));
                }
            }
            let out = args
                .output
                .unwrap_or_else(|| default_output(&args.fasta, ".surf.bed"));
            write_bed(&out, &sites).map_err(|e| (ExitCode::FAILURE, e))
        }
    }
}

fn main() -> ExitCode {
    let cmd = match parse_cli() {
        Ok(c) => c,
        Err(err) => {
            eprint!("{err}");
            if !err.ends_with('\n') {
                eprintln!();
            }
            return ExitCode::from(2);
        }
    };
    match run(cmd) {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, err)) => {
            eprintln!("error: {err}");
            code
        }
    }
}
