use std::path::PathBuf;
use std::process::Command;

use surf::annotate::PlaceholderAnnotator;
use surf::mapping::MappingMode;
use surf::pipeline::AnnotationPipeline;
use surf::restore::PlaceholderRestorer;
use surf::wavelet::{WaveletCompressor, WaveletConfig, WindowFn};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("surf_integ_{}_{}", std::process::id(), name))
}

#[test]
fn integration_pipeline_fasta_to_gff3_with_placeholders() {
    let fasta_path = temp_path("genome.fa");
    let out_path = temp_path("out.gff3");
    std::fs::write(&fasta_path, ">chr1\nACGTACGTACGTACGT\n>chr2\nTTTTAAAA\n").unwrap();

    let compressor = WaveletCompressor::new(WaveletConfig {
        scales: vec![2, 4],
        hop: 4,
        window_fn: WindowFn::Boxcar,
        mapping: MappingMode::All,
    })
    .unwrap();
    let annotator = PlaceholderAnnotator;
    let restorer = PlaceholderRestorer;
    let pipeline = AnnotationPipeline::new(&compressor, &annotator, &restorer);

    let summary = pipeline.run_files(&fasta_path, &out_path).unwrap();
    let gff_text = std::fs::read_to_string(&out_path).unwrap();
    let _ = std::fs::remove_file(&fasta_path);
    let _ = std::fs::remove_file(&out_path);

    assert_eq!(summary.contigs, 2);
    assert_eq!(summary.total_bp, 24);
    assert_eq!(summary.total_frames, 6);
    assert_eq!(summary.dim, 12);
    assert_eq!(summary.genes, 0);
    assert_eq!(gff_text, "##gff-version 3\n");
}

#[test]
fn integration_cli_fasta_only_execution() {
    let fasta_path = temp_path("cli_genome.fa");
    let out_path = temp_path("cli_out.gff3");
    std::fs::write(&fasta_path, ">c1\nACGTACGTACGTACGT\n").unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_surf"))
        .arg(&fasta_path)
        .arg("-o")
        .arg(&out_path)
        .arg("--scales")
        .arg("2,4")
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
    assert!(stderr.contains("contigs=1 bp=16 frames=7 window=4 hop=2 dim=4"));
    assert_eq!(gff_text, "##gff-version 3\n");
}
