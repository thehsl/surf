use std::process::ExitCode;

use surf::annotate::PlaceholderTrainer;
use surf::io::{default_output, parse_cli};
use surf::pipeline::SplicePipeline;
use surf::wavelet::WaveletExtractor;

fn main() -> ExitCode {
    let cli = match parse_cli(
        "usage: surf <genome.fasta> [-o <out.gff3>] [--scales <w1,w2,...>] [-w <window>] [--window-fn <boxcar|hann>] [-m <MK|WS|RY|all>] [-v]",
    ) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };
    let extractor = match WaveletExtractor::new(cli.wavelet) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };
    let trainer = PlaceholderTrainer;
    let pipeline = SplicePipeline::new(&extractor, &trainer);
    let out_path = cli
        .output
        .unwrap_or_else(|| default_output(&cli.fasta, ".surf.gff3"));
    match pipeline.run_files(&cli.fasta, &out_path) {
        Ok(s) => {
            if cli.verbose {
                let predicted = s.predicted_donors + s.predicted_acceptors;
                eprintln!(
                    "contigs={} bp={} scanned_sites={} window={} dim={} predicted={} (donor={}, acceptor={})",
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
