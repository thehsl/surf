use std::process::ExitCode;

use surf::annotate::PlaceholderAnnotator;
use surf::io::{default_output, parse_cli};
use surf::pipeline::AnnotationPipeline;
use surf::restore::PlaceholderRestorer;
use surf::wavelet::WaveletCompressor;

fn main() -> ExitCode {
    let cli = match parse_cli(
        "usage: surf <genome.fasta> [-o <out.gff3>] [--scales <w1,w2,...>] [-w <window>] [--hop <hop>] [--window-fn <boxcar|hann>] [-m <MK|WS|RY|all>] [-v]",
    ) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };
    let compressor = match WaveletCompressor::new(cli.wavelet) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };
    let annotator = PlaceholderAnnotator;
    let restorer = PlaceholderRestorer;
    let pipeline = AnnotationPipeline::new(&compressor, &annotator, &restorer);
    let out_path = cli
        .output
        .unwrap_or_else(|| default_output(&cli.fasta, ".surf.gff3"));
    match pipeline.run_files(&cli.fasta, &out_path) {
        Ok(s) => {
            if cli.verbose {
                let ratio = if s.total_frames > 0 {
                    s.total_bp as f64 / s.total_frames as f64
                } else {
                    0.0
                };
                eprintln!(
                    "contigs={} bp={} frames={} window={} hop={} dim={} compression={ratio:.2}x genes={}",
                    s.contigs, s.total_bp, s.total_frames, s.window, s.hop, s.dim, s.genes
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
