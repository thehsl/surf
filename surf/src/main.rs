use std::process::ExitCode;

use surf::annotate::{ModelStore as _, SpliceTrainer, TrainingContig};
use surf::bed::write_bed;
use surf::gff3::{SiteLabels, read_splice_sites};
use surf::io::{CliCommand, default_output, parse_cli};
use surf::mlp::{ModelStore, Trainer};
use surf::seq::{Genome, Strand, read_fasta};
use surf::wavelet::new_extractor;

fn sorted_seqids(genome: &Genome) -> Vec<&String> {
    let mut seqids: Vec<&String> = genome.keys().collect();
    seqids.sort_unstable();
    seqids
}

fn run(cmd: CliCommand) -> Result<(), (ExitCode, String)> {
    let store = ModelStore;
    let fail = |e| (ExitCode::FAILURE, e);
    let usage = |e| (ExitCode::from(2), e);
    match cmd {
        CliCommand::Train(args) => {
            let ext = new_extractor(args.wavelet).map_err(usage)?;
            let genome = read_fasta(&args.fasta).map_err(fail)?;
            let labels = read_splice_sites(&args.gff).map_err(fail)?;
            let empty = SiteLabels::default();
            let contigs: Vec<_> = sorted_seqids(&genome)
                .into_iter()
                .flat_map(|seqid| {
                    let seq = &genome[seqid];
                    [Strand::Plus, Strand::Minus].map(|strand| TrainingContig {
                        seqid,
                        seq,
                        strand,
                        labels: labels.get(&(seqid.clone(), strand)).unwrap_or(&empty),
                    })
                })
                .collect();
            if contigs
                .iter()
                .all(|c| c.labels.donors.is_empty() && c.labels.acceptors.is_empty())
            {
                return Err(fail("no exon splice sites matched FASTA/GFF3".into()));
            }
            let model = Trainer.train(&contigs, &ext);
            let out = args
                .output
                .unwrap_or_else(|| default_output(&args.fasta, ".surf.model"));
            store.save(model.as_ref(), &out).map_err(fail)
        }
        CliCommand::Predict(args) => {
            let model = store.load(&args.model).map_err(fail)?;
            let cfg = args
                .overrides
                .resolve_for_model(model.wavelet_config())
                .map_err(usage)?;
            let ext = new_extractor(cfg).map_err(usage)?;
            let genome = read_fasta(&args.fasta).map_err(fail)?;
            let sites: Vec<_> = sorted_seqids(&genome)
                .into_iter()
                .flat_map(|seqid| {
                    let seq = &genome[seqid];
                    [Strand::Plus, Strand::Minus]
                        .into_iter()
                        .flat_map(|strand| model.predict_strand(seqid, seq, strand, &ext))
                })
                .collect();
            let out = args
                .output
                .unwrap_or_else(|| default_output(&args.fasta, ".surf.bed"));
            write_bed(&out, &sites).map_err(fail)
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
