use std::path::PathBuf;
use std::process::Command;

use surf::annotate::ModelStore;
use surf::glm::{GlmModelStore, GlmTrainer};
use surf::mapping::ComplexMapping;
use surf::pipeline::{PredictPipeline, TrainPipeline};
use surf::seq::{base_code, complement_code};
use surf::wavelet::{WaveletConfig, WaveletExtractor};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("surf_integ_{}_{}", std::process::id(), name))
}

fn reverse_complement_str(dna: &str) -> String {
    const ALPHABET: [u8; 5] = *b"ACGTN";
    dna.bytes()
        .rev()
        .map(|b| ALPHABET[complement_code(base_code(b)) as usize] as char)
        .collect()
}

fn synthetic_plus_minus_dataset() -> (String, String) {
    let plus_gene = "GCGCGCCGCCGCCGGTAAGTTTTTTTTTTTTTTTCAGCCGCCGCCGGCGCG";
    let minus_gene = reverse_complement_str(plus_gene);
    let fasta = format!(">chr_plus\n{plus_gene}\n>chr_minus\n{minus_gene}\n");
    let gff = concat!(
        "##gff-version 3\n",
        "chr_plus\tsrc\tCDS\t6\t14\t.\t+\t0\tID=c1;Parent=t1\n",
        "chr_plus\tsrc\tCDS\t38\t46\t.\t+\t0\tID=c2;Parent=t1\n",
        "chr_minus\tsrc\tCDS\t6\t14\t.\t-\t0\tID=c3;Parent=t2\n",
        "chr_minus\tsrc\tCDS\t38\t46\t.\t-\t0\tID=c4;Parent=t2\n",
    )
    .to_owned();
    (fasta, gff)
}

#[test]
fn integration_train_and_predict_pipelines() {
    let fasta_path = temp_path("genome.fa");
    let gff_path = temp_path("truth.gff3");
    let model_path = temp_path("trained.surf.model");
    let out_path = temp_path("out.bed");
    let (fasta, gff) = synthetic_plus_minus_dataset();
    std::fs::write(&fasta_path, &fasta).unwrap();
    std::fs::write(&gff_path, &gff).unwrap();

    let extractor = WaveletExtractor::new(WaveletConfig {
        scales: vec![4, 6, 16],
        cycles: vec![0, 1, 2],
        mapping: ComplexMapping::Ws,
        receive: 3,
    })
    .unwrap();
    let store = GlmModelStore;
    let trainer = GlmTrainer::new();
    let train_pipeline = TrainPipeline::new(&extractor, &trainer, &store);
    let train_summary = train_pipeline
        .run_files(&fasta_path, &gff_path, &model_path)
        .unwrap();

    assert_eq!(train_summary.contigs, 2);
    assert_eq!(train_summary.total_bp, 102);
    assert_eq!(train_summary.donors, 2);
    assert_eq!(train_summary.acceptors, 2);
    assert_eq!(train_summary.window, 16);
    assert_eq!(train_summary.dim, 54);

    let model = store.load(&model_path).unwrap();
    let predict_pipeline = PredictPipeline::new(&extractor, model.as_ref());
    let predict_summary = predict_pipeline.run_files(&fasta_path, &out_path).unwrap();
    let bed_text = std::fs::read_to_string(&out_path).unwrap();

    let _ = std::fs::remove_file(&fasta_path);
    let _ = std::fs::remove_file(&gff_path);
    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&out_path);

    assert_eq!(predict_summary.contigs, 2);
    assert_eq!(predict_summary.total_bp, 102);
    assert_eq!(predict_summary.scanned_sites, 50 * 4);
    assert!(predict_summary.predicted_donors >= 2);
    assert!(predict_summary.predicted_acceptors >= 2);
    assert!(bed_text.contains("chr_plus\t14\t16\tdonor\t"));
    assert!(bed_text.contains("chr_plus\t35\t37\tacceptor\t"));
    assert!(bed_text.contains("chr_minus\t35\t37\tdonor\t"));
    assert!(bed_text.contains("chr_minus\t14\t16\tacceptor\t"));
}

#[test]
fn integration_cli_train_and_predict_modes() {
    let fasta_path = temp_path("cli_genome.fa");
    let gff_path = temp_path("cli_truth.gff3");
    let model_path = temp_path("cli.surf.model");
    let out_path = temp_path("cli_out.bed");
    let (fasta, gff) = synthetic_plus_minus_dataset();
    std::fs::write(&fasta_path, &fasta).unwrap();
    std::fs::write(&gff_path, &gff).unwrap();

    let train_out = Command::new(env!("CARGO_BIN_EXE_surf"))
        .arg("--train")
        .arg(&fasta_path)
        .arg("-g")
        .arg(&gff_path)
        .arg("-o")
        .arg(&model_path)
        .arg("--scales")
        .arg("4,6,16")
        .arg("--cycles")
        .arg("0,1,2")
        .arg("-m")
        .arg("WS")
        .arg("--receive")
        .arg("3")
        .output()
        .unwrap();
    assert!(
        train_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&train_out.stderr)
    );
    assert!(train_out.stderr.is_empty());

    let predict_out = Command::new(env!("CARGO_BIN_EXE_surf"))
        .arg(&fasta_path)
        .arg("--model")
        .arg(&model_path)
        .arg("-o")
        .arg(&out_path)
        .output()
        .unwrap();
    assert!(
        predict_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&predict_out.stderr)
    );
    assert!(predict_out.stderr.is_empty());
    let bed_text = std::fs::read_to_string(&out_path).unwrap();
    assert!(bed_text.contains("chr_plus\t14\t16\tdonor\t"));
    assert!(bed_text.contains("chr_minus\t35\t37\tdonor\t"));

    let mismatch_receive = Command::new(env!("CARGO_BIN_EXE_surf"))
        .arg(&fasta_path)
        .arg("--model")
        .arg(&model_path)
        .arg("--receive")
        .arg("5")
        .arg("-o")
        .arg(&out_path)
        .output()
        .unwrap();
    assert!(!mismatch_receive.status.success());

    let mismatch_out = Command::new(env!("CARGO_BIN_EXE_surf"))
        .arg(&fasta_path)
        .arg("--model")
        .arg(&model_path)
        .arg("-m")
        .arg("MK")
        .arg("-o")
        .arg(&out_path)
        .output()
        .unwrap();
    assert!(!mismatch_out.status.success());

    let missing_model = Command::new(env!("CARGO_BIN_EXE_surf"))
        .arg(&fasta_path)
        .output()
        .unwrap();
    assert!(!missing_model.status.success());

    let forbidden_gff = Command::new(env!("CARGO_BIN_EXE_surf"))
        .arg(&fasta_path)
        .arg("--model")
        .arg(&model_path)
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
