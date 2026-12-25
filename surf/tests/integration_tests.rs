use std::path::PathBuf;
use std::process::Command;

use surf::annotate::PlaceholderTrainer;
use surf::mapping::MappingMode;
use surf::pipeline::SplicePipeline;
use surf::wavelet::{WaveletConfig, WaveletExtractor, WindowFn};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("surf_integ_{}_{}", std::process::id(), name))
}

#[test]
fn integration_pipeline_fasta_to_gff3_with_placeholder() {
    let fasta_path = temp_path("genome.fa");
    let out_path = temp_path("out.gff3");
    std::fs::write(&fasta_path, ">chr1\nACGTAGCT\n>chr2\nTTTTAAAA\n").unwrap();

    let extractor = WaveletExtractor::new(WaveletConfig {
        scales: vec![3, 4],
        window_fn: WindowFn::Boxcar,
        mapping: MappingMode::All,
    })
    .unwrap();
    let trainer = PlaceholderTrainer;
    let pipeline = SplicePipeline::new(&extractor, &trainer);

    let summary = pipeline.run_files(&fasta_path, &out_path).unwrap();
    let gff_text = std::fs::read_to_string(&out_path).unwrap();
    let _ = std::fs::remove_file(&fasta_path);
    let _ = std::fs::remove_file(&out_path);

    assert_eq!(summary.contigs, 2);
    assert_eq!(summary.total_bp, 16);
    assert_eq!(summary.scanned_sites, 28);
    assert_eq!(summary.window, 4);
    assert_eq!(summary.dim, 12);
    assert_eq!(summary.predicted_donors, 0);
    assert_eq!(summary.predicted_acceptors, 0);
    assert_eq!(gff_text, "##gff-version 3\n");
}

#[test]
fn integration_cli_fasta_only_execution() {
    let fasta_path = temp_path("cli_genome.fa");
    let out_path = temp_path("cli_out.gff3");
    std::fs::write(&fasta_path, ">c1\nACGTAGCT\n").unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_surf"))
        .arg(&fasta_path)
        .arg("-o")
        .arg(&out_path)
        .arg("--scales")
        .arg("3,4")
        .arg("-m")
        .arg("MK")
        .arg("-v")
        .output()
        .unwrap();

    let gff_text = std::fs::read_to_string(&out_path).unwrap();
    let _ = std::fs::remove_file(&fasta_path);
    let _ = std::fs::remove_file(&out_path);

    assert!(
        output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(
            "contigs=1 bp=8 scanned_sites=14 window=4 dim=4 predicted=0 (donor=0, acceptor=0)"
        ),
        "unexpected stderr: {stderr}"
    );
    assert_eq!(gff_text, "##gff-version 3\n");
}
