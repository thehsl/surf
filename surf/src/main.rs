use std::process::ExitCode;

use surf::annotate::{
    ModelStore, PlaceholderModel, PlaceholderModelStore, PlaceholderTrainer, SpliceModel,
};
use surf::io::{CliCommand, default_output, parse_cli};
use surf::pipeline::{PredictPipeline, TrainPipeline};
use surf::wavelet::WaveletExtractor;

fn main() -> ExitCode {
    let cmd = match parse_cli() {
        Ok(parsed) => parsed,
        Err(err) => {
            eprint!("{err}");
            if !err.ends_with('\n') {
                eprintln!();
            }
            return ExitCode::from(2);
        }
    };
    let store = PlaceholderModelStore;
    match cmd {
        CliCommand::Train(args) => {
            let extractor = match WaveletExtractor::new(args.wavelet) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::from(2);
                }
            };
            let trainer = PlaceholderTrainer;
            let pipeline = TrainPipeline::new(&extractor, &trainer, &store);
            let out_path = args
                .output
                .unwrap_or_else(|| default_output(&args.fasta, ".surf.model"));
            match pipeline.run_files(&args.fasta, &args.gff, &out_path) {
                Ok(s) => {
                    if args.verbose {
                        eprintln!(
                            "mode=train contigs={} bp={} plus_donors={} plus_acceptors={} window={} dim={}",
                            s.contigs, s.total_bp, s.plus_donors, s.plus_acceptors, s.window, s.dim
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
        CliCommand::Predict(args) => {
            let extractor = match WaveletExtractor::new(args.wavelet) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::from(2);
                }
            };
            let model: Box<dyn SpliceModel> = match args.model {
                Some(ref model_path) => match store.load(model_path) {
                    Ok(m) => m,
                    Err(err) => {
                        eprintln!("error: {err}");
                        return ExitCode::FAILURE;
                    }
                },
                None => Box::new(PlaceholderModel),
            };
            let pipeline = PredictPipeline::new(&extractor, model.as_ref());
            let out_path = args
                .output
                .unwrap_or_else(|| default_output(&args.fasta, ".surf.gff3"));
            match pipeline.run_files(&args.fasta, &out_path) {
                Ok(s) => {
                    if args.verbose {
                        let predicted = s.predicted_donors + s.predicted_acceptors;
                        eprintln!(
                            "mode=predict contigs={} bp={} scanned_sites={} window={} dim={} predicted={} (donor={}, acceptor={})",
                            s.contigs,
                            s.total_bp,
                            s.scanned_sites,
                            s.window,
                            s.dim,
                            predicted,
                            s.predicted_donors,
                            s.predicted_acceptors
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
    }
}
