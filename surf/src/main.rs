use std::process::ExitCode;

use surf::annotate::ModelStore;
use surf::glm::{GlmModelStore, GlmTrainer};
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
    let store = GlmModelStore;
    match cmd {
        CliCommand::Train(args) => {
            let extractor = match WaveletExtractor::new(args.wavelet) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::from(2);
                }
            };
            let trainer = GlmTrainer::new();
            let pipeline = TrainPipeline::new(&extractor, &trainer, &store);
            let out_path = args
                .output
                .unwrap_or_else(|| default_output(&args.fasta, ".surf.model"));
            match pipeline.run_files(&args.fasta, &args.gff, &out_path) {
                Ok(_) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        CliCommand::Predict(args) => {
            let model = match store.load(&args.model) {
                Ok(m) => m,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::FAILURE;
                }
            };
            let wavelet_cfg = match args.overrides.resolve_for_model(model.wavelet_config()) {
                Ok(cfg) => cfg,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::from(2);
                }
            };
            let extractor = match WaveletExtractor::new(wavelet_cfg) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::from(2);
                }
            };
            let pipeline = PredictPipeline::new(&extractor, model.as_ref());
            let out_path = args
                .output
                .unwrap_or_else(|| default_output(&args.fasta, ".surf.gff3"));
            match pipeline.run_files(&args.fasta, &out_path) {
                Ok(_) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}
