use std::collections::HashMap;
use std::f64::consts::FRAC_1_SQRT_2;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use num_complex::Complex64;
use surf::annotate::{
    ModelStore, PlaceholderModel, PlaceholderModelStore, PlaceholderTrainer, SpliceModel,
    SpliceTrainer, TrainingContig,
};
use surf::gff3::{read_plus_splice_sites, read_plus_splice_sites_from, write_gff3, write_gff3_to};
use surf::io::{CliCommand, TextReader, TextWriter, default_output, parse_cli_from};
use surf::mapping::{ComplexMapping, MappingMode, ortho_base};
use surf::pipeline::{PredictPipeline, TrainPipeline};
use surf::seq::{
    Genome, PackedSeq, Strand, base_code, complement_code, read_fasta, read_fasta_from,
};
use surf::site::{PlusStrandLabels, PredictedSpliceSite, SpliceSiteKind, num_site_positions};
use surf::wavelet::{
    DEFAULT_CYCLES, DEFAULT_SCALES, FeatureExtractor, SiteFeatures, WaveletConfig,
    WaveletExtractor, cycle_wavelet,
};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("surf_unit_{}_{}", std::process::id(), name))
}

#[test]
fn unit_base_code() {
    assert_eq!(base_code(b'A'), 0);
    assert_eq!(base_code(b'a'), 0);
    assert_eq!(base_code(b'C'), 1);
    assert_eq!(base_code(b'c'), 1);
    assert_eq!(base_code(b'G'), 2);
    assert_eq!(base_code(b'g'), 2);
    assert_eq!(base_code(b'T'), 3);
    assert_eq!(base_code(b't'), 3);
    assert_eq!(base_code(b'N'), 4);
    assert_eq!(base_code(b'X'), 4);
}

#[test]
fn unit_complement_code() {
    assert_eq!(complement_code(0), 3);
    assert_eq!(complement_code(1), 2);
    assert_eq!(complement_code(2), 1);
    assert_eq!(complement_code(3), 0);
    assert_eq!(complement_code(4), 4);
    assert_eq!(complement_code(9), 4);
}

#[test]
fn unit_strand_as_str() {
    assert_eq!(Strand::Plus.as_str(), "+");
    assert_eq!(Strand::Minus.as_str(), "-");
}

#[test]
fn unit_packed_seq_operations() {
    let mut seq = PackedSeq::default();
    assert!(seq.is_empty());
    assert_eq!(seq.len(), 0);
    for code in [0u8, 1, 2, 3, 4, 9] {
        seq.push(code);
    }
    seq.shrink_to_fit();
    assert!(!seq.is_empty());
    assert_eq!(seq.len(), 6);
    assert_eq!(seq, PackedSeq::from_codes(&[0, 1, 2, 3, 4, 4]));
    assert_eq!(seq.get(0), 0);
    assert_eq!(seq.get(1), 1);
    assert_eq!(seq.get(2), 2);
    assert_eq!(seq.get(3), 3);
    assert_eq!(seq.get(4), 4);
    assert_eq!(seq.get(5), 4);

    assert_eq!(seq.site_window_code(2, 1, 0, Strand::Plus), 1);
    assert_eq!(seq.site_window_code(2, 1, 1, Strand::Plus), 2);
    assert_eq!(seq.site_window_code(2, 1, 2, Strand::Plus), 3);
    assert_eq!(seq.site_window_code(2, 1, 3, Strand::Plus), 4);
    assert_eq!(seq.site_window_code(0, 1, 0, Strand::Plus), 4);

    let gact = PackedSeq::from_codes(&[2, 0, 1, 3]);
    assert_eq!(gact.site_window_code(1, 1, 0, Strand::Minus), 0);
    assert_eq!(gact.site_window_code(1, 1, 1, Strand::Minus), 2);
    assert_eq!(gact.site_window_code(1, 1, 2, Strand::Minus), 3);
    assert_eq!(gact.site_window_code(1, 1, 3, Strand::Minus), 1);
    assert_eq!(gact.site_window_code(1, 1, 4, Strand::Minus), 4);
}

#[test]
fn unit_read_fasta_from_and_file() {
    let raw = b">c1 desc\nAC\nGT\n>c2\ntn\n";
    let genome = read_fasta_from(&mut Cursor::new(&raw[..]), "mem").unwrap();
    assert_eq!(genome.len(), 2);
    assert_eq!(genome["c1"], PackedSeq::from_codes(&[0, 1, 2, 3]));
    assert_eq!(genome["c2"], PackedSeq::from_codes(&[3, 4]));
    assert!(read_fasta_from(&mut Cursor::new(&b"ACGT\n"[..]), "mem").is_err());
    assert!(read_fasta_from(&mut Cursor::new(&b">c1\n"[..]), "mem").is_err());
    assert!(read_fasta_from(&mut Cursor::new(&b""[..]), "mem").is_err());

    let path = temp_path("unit_read.fa");
    std::fs::write(&path, raw).unwrap();
    let from_file = read_fasta(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(from_file, genome);
}

#[test]
fn unit_splice_site_kind_and_positions() {
    assert_eq!(
        SpliceSiteKind::Donor.as_gff3_type(),
        "five_prime_cis_splice_site"
    );
    assert_eq!(
        SpliceSiteKind::Acceptor.as_gff3_type(),
        "three_prime_cis_splice_site"
    );
    assert_eq!(num_site_positions(0), 0);
    assert_eq!(num_site_positions(1), 0);
    assert_eq!(num_site_positions(2), 1);
    assert_eq!(num_site_positions(8), 7);
}

#[test]
fn unit_complex_mapping_map_base() {
    assert_eq!(ComplexMapping::Mk.map_base(0), Complex64::new(1.0, 0.0));
    assert_eq!(ComplexMapping::Mk.map_base(1), Complex64::new(-1.0, 0.0));
    assert_eq!(ComplexMapping::Mk.map_base(2), Complex64::new(0.0, 1.0));
    assert_eq!(ComplexMapping::Mk.map_base(3), Complex64::new(0.0, -1.0));
    assert_eq!(ComplexMapping::Mk.map_base(4), Complex64::new(0.0, 0.0));

    assert_eq!(ComplexMapping::Ws.map_base(0), Complex64::new(1.0, 0.0));
    assert_eq!(ComplexMapping::Ws.map_base(1), Complex64::new(0.0, -1.0));
    assert_eq!(ComplexMapping::Ws.map_base(2), Complex64::new(0.0, 1.0));
    assert_eq!(ComplexMapping::Ws.map_base(3), Complex64::new(-1.0, 0.0));

    assert_eq!(ComplexMapping::Ry.map_base(0), Complex64::new(1.0, 0.0));
    assert_eq!(ComplexMapping::Ry.map_base(1), Complex64::new(0.0, 1.0));
    assert_eq!(ComplexMapping::Ry.map_base(2), Complex64::new(-1.0, 0.0));
    assert_eq!(ComplexMapping::Ry.map_base(3), Complex64::new(0.0, -1.0));
}

#[test]
fn unit_mapping_mode_and_ortho_base() {
    assert_eq!(MappingMode::parse("mk"), Some(MappingMode::Mk));
    assert_eq!(MappingMode::parse("ws"), Some(MappingMode::Ws));
    assert_eq!(MappingMode::parse("ry"), Some(MappingMode::Ry));
    assert_eq!(MappingMode::parse("ortho"), Some(MappingMode::Ortho));
    assert_eq!(MappingMode::parse("all"), None);
    assert_eq!(MappingMode::parse("none"), None);

    assert_eq!(MappingMode::Mk.as_complex(), Some(ComplexMapping::Mk));
    assert_eq!(MappingMode::Ws.as_complex(), Some(ComplexMapping::Ws));
    assert_eq!(MappingMode::Ry.as_complex(), Some(ComplexMapping::Ry));
    assert_eq!(MappingMode::Ortho.as_complex(), None);

    assert_eq!(MappingMode::Mk.channels(), 1);
    assert_eq!(MappingMode::Ortho.channels(), 3);

    assert_eq!(ortho_base(0), [FRAC_1_SQRT_2, 0.0, 0.5]);
    assert_eq!(ortho_base(1), [0.0, FRAC_1_SQRT_2, -0.5]);
    assert_eq!(ortho_base(2), [0.0, -FRAC_1_SQRT_2, -0.5]);
    assert_eq!(ortho_base(3), [-FRAC_1_SQRT_2, 0.0, 0.5]);
    assert_eq!(ortho_base(4), [0.0, 0.0, 0.0]);
    assert_eq!(ortho_base(9), [0.0, 0.0, 0.0]);
}

#[test]
fn unit_wavelet_config() {
    let def = WaveletConfig::default();
    assert_eq!(def.scales, DEFAULT_SCALES.to_vec());
    assert_eq!(def.cycles, DEFAULT_CYCLES.to_vec());
    assert_eq!(def.max_window(), *DEFAULT_SCALES.iter().max().unwrap());
    assert_eq!(def.mapping, MappingMode::Ortho);
    assert_eq!(
        def.valid_pairs().len(),
        DEFAULT_SCALES.len() * DEFAULT_CYCLES.len()
    );
    assert!(def.validate().is_ok());

    let mixed = WaveletConfig {
        scales: vec![3, 4],
        cycles: vec![0, 1, 2],
        mapping: MappingMode::Ortho,
    };
    assert_eq!(
        mixed.valid_pairs(),
        vec![(3, 0), (3, 1), (4, 0), (4, 1), (4, 2)]
    );
    assert!(mixed.validate().is_ok());

    assert!(
        WaveletConfig {
            scales: vec![],
            cycles: vec![1],
            mapping: MappingMode::Mk,
        }
        .validate()
        .is_err()
    );
    assert!(
        WaveletConfig {
            scales: vec![2],
            cycles: vec![1],
            mapping: MappingMode::Mk,
        }
        .validate()
        .is_err()
    );
    assert!(
        WaveletConfig {
            scales: vec![4],
            cycles: vec![],
            mapping: MappingMode::Mk,
        }
        .validate()
        .is_err()
    );
    assert!(
        WaveletConfig {
            scales: vec![4],
            cycles: vec![3],
            mapping: MappingMode::Mk,
        }
        .validate()
        .is_err()
    );
}

#[test]
fn unit_cycle_wavelet_hand_calculated() {
    let w4_0 = cycle_wavelet(4, 0).unwrap();
    assert_eq!(w4_0.len(), 4);
    for a in &w4_0 {
        assert!((*a - Complex64::new(0.5, 0.0)).norm() < 1e-12);
    }
    let norm_sq0: f64 = w4_0.iter().map(|z| z.norm_sqr()).sum();
    assert!((norm_sq0 - 1.0).abs() < 1e-12);

    let w4_1 = cycle_wavelet(4, 1).unwrap();
    assert_eq!(w4_1.len(), 4);
    let q = FRAC_1_SQRT_2 / 2.0;
    let expected1 = [
        Complex64::new(-q, q),
        Complex64::new(q, q),
        Complex64::new(q, -q),
        Complex64::new(-q, -q),
    ];
    for (a, b) in w4_1.iter().zip(expected1) {
        assert!((a - b).norm() < 1e-12, "got {a}, expected {b}");
    }
    let sum1: Complex64 = w4_1.iter().copied().sum();
    assert!(sum1.norm() < 1e-12);
    let norm_sq1: f64 = w4_1.iter().map(|z| z.norm_sqr()).sum();
    assert!((norm_sq1 - 1.0).abs() < 1e-12);

    let w4_2 = cycle_wavelet(4, 2).unwrap();
    let expected2 = [
        Complex64::new(0.0, -0.5),
        Complex64::new(0.0, 0.5),
        Complex64::new(0.0, -0.5),
        Complex64::new(0.0, 0.5),
    ];
    for (a, b) in w4_2.iter().zip(expected2) {
        assert!((a - b).norm() < 1e-12, "got {a}, expected {b}");
    }
    let sum2: Complex64 = w4_2.iter().copied().sum();
    assert!(sum2.norm() < 1e-12);
    let norm_sq2: f64 = w4_2.iter().map(|z| z.norm_sqr()).sum();
    assert!((norm_sq2 - 1.0).abs() < 1e-12);

    assert!(cycle_wavelet(1, 1).is_err());
    assert!(cycle_wavelet(4, 3).is_err());
}

#[test]
fn unit_site_features_accessors() {
    let sf = SiteFeatures {
        dim: 2,
        values: vec![1.0, 2.0, 3.0, 4.0],
    };
    assert_eq!(sf.num_sites(), 2);
    assert_eq!(sf.site(0), &[1.0, 2.0]);
    assert_eq!(sf.site(1), &[3.0, 4.0]);

    let empty = SiteFeatures {
        dim: 2,
        values: Vec::new(),
    };
    assert_eq!(empty.num_sites(), 0);
}

#[test]
fn unit_wavelet_extractor_hand_calculated() {
    let def_ext = WaveletExtractor::new(WaveletConfig::default()).unwrap();
    assert_eq!(
        def_ext.dim(),
        DEFAULT_SCALES.len() * DEFAULT_CYCLES.len() * 6
    );

    let mk_ext = WaveletExtractor::new(WaveletConfig {
        scales: vec![4],
        cycles: vec![1],
        mapping: MappingMode::Mk,
    })
    .unwrap();
    assert_eq!(mk_ext.dim(), 2);

    let acgt = PackedSeq::from_codes(&[0, 1, 2, 3]);
    let mut out = vec![0.0; 2];
    mk_ext.extract_site(&acgt, 1, Strand::Plus, &mut out);
    for (a, b) in out.iter().zip([-FRAC_1_SQRT_2, FRAC_1_SQRT_2]) {
        assert!((a - b).abs() < 1e-12, "got {a}, expected {b}");
    }

    let mk_multi = WaveletExtractor::new(WaveletConfig {
        scales: vec![4],
        cycles: vec![0, 1, 2],
        mapping: MappingMode::Mk,
    })
    .unwrap();
    assert_eq!(mk_multi.dim(), 6);
    let mut multi_out = vec![0.0; 6];
    mk_multi.extract_site(&acgt, 1, Strand::Plus, &mut multi_out);
    for (a, b) in multi_out
        .iter()
        .zip([0.0, 0.0, -FRAC_1_SQRT_2, FRAC_1_SQRT_2, -1.0, 1.0])
    {
        assert!((a - b).abs() < 1e-12, "got {a}, expected {b}");
    }

    let aacg = PackedSeq::from_codes(&[0, 0, 1, 2]);
    let mk_dc = WaveletExtractor::new(WaveletConfig {
        scales: vec![4],
        cycles: vec![0],
        mapping: MappingMode::Mk,
    })
    .unwrap();
    let mut dc_out = vec![0.0; 2];
    mk_dc.extract_site(&aacg, 1, Strand::Plus, &mut dc_out);
    for (a, b) in dc_out.iter().zip([0.5, 0.5]) {
        assert!((a - b).abs() < 1e-12, "got {a}, expected {b}");
    }

    let agtc = PackedSeq::from_codes(&[0, 2, 3, 1]);
    let mut out_agtc = vec![0.0; 2];
    mk_ext.extract_site(&agtc, 1, Strand::Plus, &mut out_agtc);
    assert!((out[0] - out_agtc[0]).abs() > 1e-6 || (out[1] - out_agtc[1]).abs() > 1e-6);

    let ortho_ext = WaveletExtractor::new(WaveletConfig {
        scales: vec![4],
        cycles: vec![1],
        mapping: MappingMode::Ortho,
    })
    .unwrap();
    assert_eq!(ortho_ext.dim(), 6);
    let mut ortho_out = vec![0.0; 6];
    ortho_ext.extract_site(&acgt, 1, Strand::Plus, &mut ortho_out);
    let expected_ortho = [0.0, -0.5, 0.0, -0.5, -FRAC_1_SQRT_2, 0.0];
    for (a, b) in ortho_out.iter().zip(expected_ortho) {
        assert!((a - b).abs() < 1e-12, "got {a}, expected {b}");
    }

    let ortho_dc = WaveletExtractor::new(WaveletConfig {
        scales: vec![4],
        cycles: vec![0],
        mapping: MappingMode::Ortho,
    })
    .unwrap();
    let mut ortho_dc_out = vec![0.0; 6];
    ortho_dc.extract_site(&aacg, 1, Strand::Plus, &mut ortho_dc_out);
    let expected_ortho_dc = [FRAC_1_SQRT_2, 0.0, 0.0, 0.0, 0.0, 0.0];
    for (a, b) in ortho_dc_out.iter().zip(expected_ortho_dc) {
        assert!((a - b).abs() < 1e-12, "got {a}, expected {b}");
    }

    let gact = PackedSeq::from_codes(&[2, 0, 1, 3]);
    let rc_gact = PackedSeq::from_codes(&[0, 2, 3, 1]);
    let mut minus_out = vec![0.0; 2];
    let mut plus_rc_out = vec![0.0; 2];
    mk_ext.extract_site(&gact, 1, Strand::Minus, &mut minus_out);
    mk_ext.extract_site(&rc_gact, 1, Strand::Plus, &mut plus_rc_out);
    for (a, b) in minus_out.iter().zip(plus_rc_out) {
        assert!((a - b).abs() < 1e-12);
    }

    let pos_batch = mk_ext.extract_positions(&gact, Strand::Plus, &[0, 2]);
    assert_eq!(pos_batch.num_sites(), 2);
    let strand_all = mk_ext.extract_strand(&gact, Strand::Plus);
    assert_eq!(strand_all.num_sites(), 3);
    assert_eq!(pos_batch.site(0), strand_all.site(0));
    assert_eq!(pos_batch.site(1), strand_all.site(2));
    for pos in 0..3 {
        let mut single = vec![0.0; 2];
        mk_ext.extract_site(&gact, pos, Strand::Plus, &mut single);
        assert_eq!(strand_all.site(pos), single.as_slice());
    }
}

#[test]
fn unit_read_plus_splice_sites_from_and_file() {
    let raw = concat!(
        "##gff-version 3\n",
        "c1\tsrc\tCDS\t1\t10\t.\t+\t0\tID=c1;Parent=t1\n",
        "c1\tsrc\tCDS\t21\t30\t.\t+\t0\tID=c2;Parent=t1\n",
        "c1\tsrc\tCDS\t5\t10\t.\t+\t0\tID=c3;Parent=t2\n",
        "c1\tsrc\tCDS\t21\t28\t.\t+\t0\tID=c4;Parent=t2\n",
        "c1\tsrc\tCDS\t35\t40\t.\t+\t0\tID=c5;Parent=t2\n",
        "c1\tsrc\tCDS\t1\t10\t.\t-\t0\tID=c6;Parent=t3\n",
        "c1\tsrc\tCDS\t21\t30\t.\t-\t0\tID=c7;Parent=t3\n",
        "c1\tsrc\texon\t1\t10\t.\t+\t.\tID=e1;Parent=t4\n",
        "c1\tsrc\texon\t21\t30\t.\t+\t.\tID=e2;Parent=t4\n",
        "##FASTA\n",
        ">c1\nACGT\n",
    );
    let labels = read_plus_splice_sites_from(&mut Cursor::new(raw.as_bytes()), "mem").unwrap();
    assert_eq!(labels.len(), 1);
    assert_eq!(
        labels["c1"],
        PlusStrandLabels {
            donors: vec![10, 28],
            acceptors: vec![18, 32],
        }
    );

    let path = temp_path("unit_labels.gff3");
    std::fs::write(&path, raw).unwrap();
    let from_file = read_plus_splice_sites(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(from_file, labels);
}

#[test]
fn unit_placeholder_trainer_model_and_store() {
    let ext = WaveletExtractor::new(WaveletConfig {
        scales: vec![4],
        cycles: vec![1],
        mapping: MappingMode::Mk,
    })
    .unwrap();
    let seq = PackedSeq::from_codes(&[0, 1, 2, 3]);
    let labels = PlusStrandLabels::default();
    let model = PlaceholderTrainer.train(
        &[TrainingContig {
            seqid: "chr1",
            seq: &seq,
            labels: &labels,
        }],
        &ext,
    );
    assert!(
        model
            .predict_strand("chr1", &seq, Strand::Plus, &ext)
            .is_empty()
    );
    assert!(
        model
            .predict_strand("chr1", &seq, Strand::Minus, &ext)
            .is_empty()
    );
    assert!(
        PlaceholderModel
            .predict_strand("chr1", &seq, Strand::Plus, &ext)
            .is_empty()
    );

    let model_path = temp_path("placeholder.surf.model");
    PlaceholderModelStore
        .save(model.as_ref(), &model_path)
        .unwrap();
    let loaded = PlaceholderModelStore.load(&model_path).unwrap();
    assert!(
        loaded
            .predict_strand("chr1", &seq, Strand::Plus, &ext)
            .is_empty()
    );
    std::fs::write(&model_path, "corrupt").unwrap();
    assert!(PlaceholderModelStore.load(&model_path).is_err());
    let _ = std::fs::remove_file(&model_path);
}

#[test]
fn unit_write_gff3() {
    let sites = vec![
        PredictedSpliceSite {
            seqid: "c1".into(),
            pos: 2,
            strand: Strand::Plus,
            kind: SpliceSiteKind::Donor,
            score: 0.95,
        },
        PredictedSpliceSite {
            seqid: "c1".into(),
            pos: 10,
            strand: Strand::Minus,
            kind: SpliceSiteKind::Acceptor,
            score: f64::NAN,
        },
    ];
    let mut buf = Vec::new();
    write_gff3_to(&mut buf, "surf", &sites, "mem").unwrap();
    let text = String::from_utf8(buf).unwrap();
    assert_eq!(
        text,
        concat!(
            "##gff-version 3\n",
            "c1\tsurf\tfive_prime_cis_splice_site\t3\t4\t0.950000\t+\t.\tID=ss1\n",
            "c1\tsurf\tthree_prime_cis_splice_site\t11\t12\t.\t-\t.\tID=ss2\n",
        )
    );

    let path = temp_path("unit_out.gff3");
    write_gff3(&path, "surf", &sites).unwrap();
    let disk = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(disk, text);
}

#[test]
fn unit_text_reader_writer_plain_and_gzip() {
    for suffix in ["plain.txt", "compressed.txt.gz"] {
        let path = temp_path(suffix);
        {
            let mut w = TextWriter::create(&path).unwrap();
            writeln!(w.writer(), "hello\nworld").unwrap();
            w.finish().unwrap();
        }
        let mut r = TextReader::open(&path).unwrap();
        let mut content = String::new();
        r.reader().read_to_string(&mut content).unwrap();
        r.finish().unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(content, "hello\nworld\n");
    }
}

#[test]
fn unit_parse_cli_from_and_default_output() {
    let train = parse_cli_from([
        "surf",
        "--train",
        "genome.fa",
        "-g",
        "truth.gff3",
        "-o",
        "out.model",
        "--scales",
        "3,4,16",
        "--cycles",
        "0,1,2",
        "-m",
        "MK",
    ])
    .unwrap();
    match train {
        CliCommand::Train(args) => {
            assert_eq!(args.fasta, PathBuf::from("genome.fa"));
            assert_eq!(args.gff, PathBuf::from("truth.gff3"));
            assert_eq!(args.output, Some(PathBuf::from("out.model")));
            assert_eq!(args.wavelet.scales, vec![3, 4, 16]);
            assert_eq!(args.wavelet.cycles, vec![0, 1, 2]);
            assert_eq!(args.wavelet.mapping, MappingMode::Mk);
        }
        CliCommand::Predict(_) => panic!("expected train command"),
    }

    let predict = parse_cli_from([
        "surf",
        "genome.fa",
        "--model",
        "out.model",
        "-w=8",
        "-o",
        "out.gff3",
    ])
    .unwrap();
    match predict {
        CliCommand::Predict(args) => {
            assert_eq!(args.fasta, PathBuf::from("genome.fa"));
            assert_eq!(args.model, Some(PathBuf::from("out.model")));
            assert_eq!(args.output, Some(PathBuf::from("out.gff3")));
            assert_eq!(args.wavelet.scales, vec![8]);
            assert_eq!(args.wavelet.cycles, DEFAULT_CYCLES.to_vec());
            assert_eq!(args.wavelet.mapping, MappingMode::Ortho);
        }
        CliCommand::Train(_) => panic!("expected predict command"),
    }

    let predict_default = parse_cli_from(["surf", "genome.fa"]).unwrap();
    match predict_default {
        CliCommand::Predict(args) => {
            assert_eq!(args.fasta, PathBuf::from("genome.fa"));
            assert_eq!(args.model, None);
            assert_eq!(args.output, None);
            assert_eq!(args.wavelet.scales, DEFAULT_SCALES.to_vec());
            assert_eq!(args.wavelet.cycles, DEFAULT_CYCLES.to_vec());
            assert_eq!(args.wavelet.mapping, MappingMode::Ortho);
        }
        CliCommand::Train(_) => panic!("expected predict command"),
    }

    assert!(parse_cli_from(["surf"]).is_err());
    assert!(parse_cli_from(["surf", "--train", "a.fa"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "-g", "truth.gff3"]).is_err());
    assert!(parse_cli_from(["surf", "--train", "a.fa", "-g", "t.gff3", "--model", "m"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--scales", "3,4", "-w", "8"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "-w", "2"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--scales", "2,4"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--scales", ""]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--cycles", ""]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "-w", "4", "--cycles", "3"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--window-fn", "hann"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "-m", "all"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "-m", "BAD"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "-v"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--unknown"]).is_err());

    assert_eq!(
        default_output(Path::new("/tmp/test.fasta.gz"), ".surf.gff3"),
        PathBuf::from("/tmp/test.surf.gff3")
    );
    assert_eq!(
        default_output(Path::new("chr1.fa"), ".surf.model"),
        PathBuf::from("chr1.surf.model")
    );
}

#[test]
fn unit_train_and_predict_pipelines_run_genome() {
    struct RecordingTrainer {
        seen: Mutex<Vec<(String, usize, usize)>>,
    }

    impl SpliceTrainer for RecordingTrainer {
        fn train(
            &self,
            plus_contigs: &[TrainingContig<'_>],
            _extractor: &dyn FeatureExtractor,
        ) -> Box<dyn SpliceModel> {
            let mut guard = self.seen.lock().unwrap();
            for c in plus_contigs {
                guard.push((
                    c.seqid.to_owned(),
                    c.labels.donors.len(),
                    c.labels.acceptors.len(),
                ));
            }
            Box::new(StubModel)
        }
    }

    struct StubModel;

    impl SpliceModel for StubModel {
        fn predict_strand(
            &self,
            seqid: &str,
            seq: &PackedSeq,
            strand: Strand,
            extractor: &dyn FeatureExtractor,
        ) -> Vec<PredictedSpliceSite> {
            let feats = extractor.extract_strand(seq, strand);
            assert_eq!(feats.num_sites(), num_site_positions(seq.len()));
            let kind = match strand {
                Strand::Plus => SpliceSiteKind::Donor,
                Strand::Minus => SpliceSiteKind::Acceptor,
            };
            vec![PredictedSpliceSite {
                seqid: seqid.to_owned(),
                pos: 1,
                strand,
                kind,
                score: 0.75,
            }]
        }
    }

    let extractor = WaveletExtractor::new(WaveletConfig {
        scales: vec![4],
        cycles: vec![1],
        mapping: MappingMode::Mk,
    })
    .unwrap();
    let trainer = RecordingTrainer {
        seen: Mutex::new(Vec::new()),
    };
    let store = PlaceholderModelStore;
    let train_pipeline = TrainPipeline::new(&extractor, &trainer, &store);

    let mut genome = Genome::new();
    genome.insert("c2".into(), PackedSeq::from_codes(&[0, 0, 0, 0]));
    genome.insert("c1".into(), PackedSeq::from_codes(&[0, 2, 1, 1, 3]));
    let mut labels = HashMap::new();
    labels.insert(
        "c1".into(),
        PlusStrandLabels {
            donors: vec![1],
            acceptors: vec![2],
        },
    );

    let (model, train_summary) = train_pipeline.run_genome(&genome, &labels);
    assert_eq!(
        *trainer.seen.lock().unwrap(),
        vec![("c1".to_owned(), 1, 1), ("c2".to_owned(), 0, 0)]
    );
    assert_eq!(train_summary.contigs, 2);
    assert_eq!(train_summary.total_bp, 9);
    assert_eq!(train_summary.plus_donors, 1);
    assert_eq!(train_summary.plus_acceptors, 1);
    assert_eq!(train_summary.window, 4);
    assert_eq!(train_summary.dim, 2);

    let predict_pipeline = PredictPipeline::new(&extractor, model.as_ref());
    let (sites, predict_summary) = predict_pipeline.run_genome(&genome);
    assert_eq!(predict_summary.contigs, 2);
    assert_eq!(predict_summary.total_bp, 9);
    assert_eq!(predict_summary.scanned_sites, (4 + 3) * 2);
    assert_eq!(predict_summary.window, 4);
    assert_eq!(predict_summary.dim, 2);
    assert_eq!(predict_summary.predicted_donors, 2);
    assert_eq!(predict_summary.predicted_acceptors, 2);
    assert_eq!(sites.len(), 4);
    assert_eq!(sites[0].seqid, "c1");
    assert_eq!(sites[0].strand, Strand::Plus);
    assert_eq!(sites[1].seqid, "c1");
    assert_eq!(sites[1].strand, Strand::Minus);
    assert_eq!(sites[2].seqid, "c2");
    assert_eq!(sites[2].strand, Strand::Plus);
    assert_eq!(sites[3].seqid, "c2");
    assert_eq!(sites[3].strand, Strand::Minus);
}
