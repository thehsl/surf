use std::path::PathBuf;
use std::process::Command;

use surf::annotate::{ModelStore, PlaceholderModelStore, PlaceholderTrainer};
use surf::mapping::MappingMode;
use surf::pipeline::{PredictPipeline, TrainPipeline};
use surf::wavelet::{WaveletConfig, WaveletExtractor, WindowFn};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("surf_integ_{}_{}", std::process::id(), name))
}

#[test]
fn integration_train_and_predict_pipelines() {
    let fasta_path = temp_path("genome.fa");
    let gff_path = temp_path("truth.gff3");
    let model_path = temp_path("trained.surf.model");
    let out_path = temp_path("out.gff3");

    std::fs::write(
        &fasta_path,
        ">chr1\nACGTACGTACGTACGTACGTACGT\n>chr2\nTTTTAAAA\n",
    )
    .unwrap();
    std::fs::write(
        &gff_path,
        concat!(
            "##gff-version 3\n",
            "chr1\tsrc\tCDS\t1\t4\t.\t+\t0\tID=c1;Parent=t1\n",
            "chr1\tsrc\tCDS\t13\t20\t.\t+\t0\tID=c2;Parent=t1\n",
        ),
    )
    .unwrap();

    let extractor = WaveletExtractor::new(WaveletConfig {
        scales: vec![3, 4],
        window_fn: WindowFn::Boxcar,
        mapping: MappingMode::All,
    })
    .unwrap();
    let trainer = PlaceholderTrainer;
    let store = PlaceholderModelStore;
    let train_pipeline = TrainPipeline::new(&extractor, &trainer, &store);
    let train_summary = train_pipeline
        .run_files(&fasta_path, &gff_path, &model_path)
        .unwrap();

    assert_eq!(train_summary.contigs, 2);
    assert_eq!(train_summary.total_bp, 32);
    assert_eq!(train_summary.plus_donors, 1);
    assert_eq!(train_summary.plus_acceptors, 1);
    assert_eq!(train_summary.window, 4);
    assert_eq!(train_summary.dim, 12);

    let model = store.load(&model_path).unwrap();
    let predict_pipeline = PredictPipeline::new(&extractor, model.as_ref());
    let predict_summary = predict_pipeline.run_files(&fasta_path, &out_path).unwrap();
    let gff_text = std::fs::read_to_string(&out_path).unwrap();

    let _ = std::fs::remove_file(&fasta_path);
    let _ = std::fs::remove_file(&gff_path);
    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&out_path);

    assert_eq!(predict_summary.contigs, 2);
    assert_eq!(predict_summary.total_bp, 32);
    assert_eq!(predict_summary.scanned_sites, (23 + 7) * 2);
    assert_eq!(predict_summary.window, 4);
    assert_eq!(predict_summary.dim, 12);
    assert_eq!(predict_summary.predicted_donors, 0);
    assert_eq!(predict_summary.predicted_acceptors, 0);
    assert_eq!(gff_text, "##gff-version 3\n");
}

#[test]
fn integration_cli_train_and_predict_modes() {
    let fasta_path = temp_path("cli_genome.fa");
    let gff_path = temp_path("cli_truth.gff3");
    let model_path = temp_path("cli.surf.model");
    let out_path = temp_path("cli_out.gff3");

    std::fs::write(&fasta_path, ">c1\nACGTAGCTACGTAGCT\n").unwrap();
    std::fs::write(
        &gff_path,
        concat!(
            "##gff-version 3\n",
            "c1\tsrc\tCDS\t1\t4\t.\t+\t0\tID=c1;Parent=t1\n",
            "c1\tsrc\tCDS\t11\t16\t.\t+\t0\tID=c2;Parent=t1\n",
        ),
    )
    .unwrap();

    let train_out = Command::new(env!("CARGO_BIN_EXE_surf"))
        .arg("--train")
        .arg(&fasta_path)
        .arg("-g")
        .arg(&gff_path)
        .arg("-o")
        .arg(&model_path)
        .arg("--scales")
        .arg("3,4")
        .arg("-m")
        .arg("MK")
        .arg("-v")
        .output()
        .unwrap();
    assert!(
        train_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&train_out.stderr)
    );
    let train_stderr = String::from_utf8_lossy(&train_out.stderr);
    assert!(
        train_stderr
            .contains("mode=train contigs=1 bp=16 plus_donors=1 plus_acceptors=1 window=4 dim=4"),
        "unexpected train stderr: {train_stderr}"
    );

    let predict_out = Command::new(env!("CARGO_BIN_EXE_surf"))
        .arg(&fasta_path)
        .arg("--model")
        .arg(&model_path)
        .arg("-o")
        .arg(&out_path)
        .arg("--scales")
        .arg("3,4")
        .arg("-m")
        .arg("MK")
        .arg("-v")
        .output()
        .unwrap();
    assert!(
        predict_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&predict_out.stderr)
    );
    let predict_stderr = String::from_utf8_lossy(&predict_out.stderr);
    assert!(
        predict_stderr.contains(
            "mode=predict contigs=1 bp=16 scanned_sites=30 window=4 dim=4 predicted=0 (donor=0, acceptor=0)"
        ),
        "unexpected predict stderr: {predict_stderr}"
    );
    assert_eq!(
        std::fs::read_to_string(&out_path).unwrap(),
        "##gff-version 3\n"
    );

    let fasta_only = Command::new(env!("CARGO_BIN_EXE_surf"))
        .arg(&fasta_path)
        .arg("-o")
        .arg(&out_path)
        .output()
        .unwrap();
    assert!(
        fasta_only.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&fasta_only.stderr)
    );

    let forbidden_gff = Command::new(env!("CARGO_BIN_EXE_surf"))
        .arg(&fasta_path)
        .arg("-g")
        .arg(&gff_path)
        .output()
        .unwrap();
    assert!(!forbidden_gff.status.success());

    let _ = std::fs::remove_file(&fasta_path);
    let _ = std::fs::remove_file(&gff_path);
    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&out_path);
}
