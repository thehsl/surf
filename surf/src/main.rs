use std::process::ExitCode;

use surf::annotate::ModelStore;
use surf::glm::{GlmModelStore, GlmTrainer};
use surf::io::{CliCommand, default_output, parse_cli};
use surf::pipeline::{PredictPipeline, TrainPipeline};
use surf::wavelet::{WaveletConfig, WaveletExtractor};

fn build_extractor(cfg: WaveletConfig) -> Result<WaveletExtractor, ExitCode> {
    WaveletExtractor::new(cfg).map_err(|err| {
        eprintln!("error: {err}");
        ExitCode::from(2)
    })
}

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
            let Ok(extractor) = build_extractor(args.wavelet) else {
                return ExitCode::from(2);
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
            let Ok(extractor) = build_extractor(wavelet_cfg) else {
                return ExitCode::from(2);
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
