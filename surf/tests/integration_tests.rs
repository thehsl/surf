use std::path::PathBuf;
use std::process::Command;

use surf::seq::{base_code, complement_code};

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

fn synthetic_dataset() -> (String, String) {
    let plus_gene = "GCGCGCCGCCGCCGGTAAGTTTTTTTTTTTTTTTCAGCCGCCGCCGGCGCG";
    let minus_gene = reverse_complement_str(plus_gene);
    let fasta = format!(">chr_plus\n{plus_gene}\n>chr_minus\n{minus_gene}\n");
    let gff = concat!(
        "##gff-version 3\n",
        "chr_plus\tsrc\texon\t6\t14\t.\t+\t.\tID=c1;Parent=t1\n",
        "chr_plus\tsrc\texon\t38\t46\t.\t+\t.\tID=c2;Parent=t1\n",
        "chr_minus\tsrc\texon\t6\t14\t.\t-\t.\tID=c3;Parent=t2\n",
        "chr_minus\tsrc\texon\t38\t46\t.\t-\t.\tID=c4;Parent=t2\n",
    )
    .to_owned();
    (fasta, gff)
}

#[test]
fn integration_cli_train_and_predict_modes() {
    let fasta_path = temp_path("cli_genome.fa");
    let gff_path = temp_path("cli_truth.gff3");
    let model_path = temp_path("cli.surf.model");
    let out_path = temp_path("cli_out.bed");
    let (fasta, gff) = synthetic_dataset();
    std::fs::write(&fasta_path, &fasta).unwrap();
    std::fs::write(&gff_path, &gff).unwrap();

    let train_out = Command::new(env!("CARGO_BIN_EXE_surf"))
        .args(["--train", "--scales", "4,6,16", "--cycles", "0,1,2"])
        .arg(&fasta_path)
        .arg("-g")
        .arg(&gff_path)
        .arg("-o")
        .arg(&model_path)
        .output()
        .unwrap();
    assert!(
        train_out.status.success(),
        "{}",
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
        "{}",
        String::from_utf8_lossy(&predict_out.stderr)
    );
    assert!(predict_out.stderr.is_empty());
    let bed_text = std::fs::read_to_string(&out_path).unwrap();
    assert!(bed_text.contains("chr_plus\t14\t16\tdonor\t"));
    assert!(bed_text.contains("chr_plus\t35\t37\tacceptor\t"));
    assert!(bed_text.contains("chr_minus\t35\t37\tdonor\t"));
    assert!(bed_text.contains("chr_minus\t14\t16\tacceptor\t"));

    let empty_gff = temp_path("cli_empty.gff3");
    std::fs::write(&empty_gff, "##gff-version 3\n").unwrap();
    for bad_args in [
        vec!["--model", model_path.to_str().unwrap(), "--scales", "4,8"],
        vec![],
        vec![
            "--model",
            model_path.to_str().unwrap(),
            "-g",
            gff_path.to_str().unwrap(),
        ],
        vec!["--train", "-g", empty_gff.to_str().unwrap()],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_surf"))
            .arg(&fasta_path)
            .args(&bad_args)
            .output()
            .unwrap();
        assert!(!out.status.success());
    }

    let _ = std::fs::remove_file(&fasta_path);
    let _ = std::fs::remove_file(&gff_path);
    let _ = std::fs::remove_file(&empty_gff);
    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&out_path);
}
