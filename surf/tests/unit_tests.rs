use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use surf::bed::{PredictedSpliceSite, SpliceSiteKind, write_bed, write_bed_to};
use surf::gff3::{SiteLabels, read_splice_sites, read_splice_sites_from};
use surf::io::{
    CliCommand, WaveletOverrides, default_output, parse_cli_from, with_reader, with_writer,
};
use surf::nn::{Model, TrainingContig};
use surf::seq::{
    PackedSeq, Strand, base_code, complement_code, num_site_positions, read_fasta, read_fasta_from,
};
use surf::wavelet::{DEFAULT_CYCLES, DEFAULT_SCALES, WaveletConfig, map_base, new_extractor};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("surf_unit_{}_{}", std::process::id(), name))
}

#[test]
fn unit_seq_primitives() {
    assert_eq!(base_code(b'A'), 0);
    assert_eq!(base_code(b'a'), 0);
    assert_eq!(base_code(b'C'), 1);
    assert_eq!(base_code(b'G'), 2);
    assert_eq!(base_code(b'T'), 3);
    assert_eq!(base_code(b'N'), 4);
    assert_eq!(complement_code(0), 3);
    assert_eq!(complement_code(1), 2);
    assert_eq!(complement_code(2), 1);
    assert_eq!(complement_code(3), 0);
    assert_eq!(complement_code(4), 4);
    assert_eq!(num_site_positions(0), 0);
    assert_eq!(num_site_positions(1), 0);
    assert_eq!(num_site_positions(5), 4);

    let seq = PackedSeq::from_codes(&[0, 1, 2, 3, 4]);
    assert_eq!(seq.len(), 5);
    assert!(!seq.is_empty());
    let mut buf = Vec::new();
    seq.unpack_range(1, 4, &mut buf);
    assert_eq!(buf, vec![1, 2, 3]);
    seq.unpack_revcomp_range(1, 4, &mut buf);
    assert_eq!(buf, vec![0, 1, 2]);
}

#[test]
fn unit_read_fasta() {
    let raw = b">c1 desc\nACgt\nN\n>c2\nTT\n";
    let g = read_fasta_from(&mut Cursor::new(&raw[..]), "mem").unwrap();
    assert_eq!(g["c1"].len(), 5);
    assert_eq!(g["c2"].len(), 2);
    assert!(read_fasta_from(&mut Cursor::new(&b""[..]), "mem").is_err());
    assert!(read_fasta_from(&mut Cursor::new(&b"ACGT\n"[..]), "mem").is_err());
    assert!(read_fasta_from(&mut Cursor::new(&b">c1\n>c2\nAA\n"[..]), "mem").is_err());
    assert!(read_fasta_from(&mut Cursor::new(&b">c1\nAA\n>c1\nTT\n"[..]), "mem").is_err());

    let p = temp_path("unit.fa");
    std::fs::write(&p, raw).unwrap();
    assert_eq!(read_fasta(&p).unwrap(), g);
    let _ = std::fs::remove_file(&p);
}

#[test]
fn unit_read_gff3() {
    let raw = concat!(
        "##gff-version 3\n",
        "c1\tsrc\tgene\t1\t50\t.\t+\t.\tID=g1\n",
        "c1\tsrc\tpseudogene\t1\t50\t.\t+\t.\tID=pg1\n",
        "c1\tsrc\texon\t10\t20\t.\t+\t.\tID=a;Parent=t1\n",
        "c1\tsrc\texon\t12\t18\t.\t+\t.\tID=a2;Parent=t1\n",
        "c1\tsrc\texon\t31\t40\t.\t+\t.\tID=b;Parent=t1\n",
        "c1\tsrc\texon\t5\t15\t.\t+\t.\tID=gex1;Parent=g1\n",
        "c1\tsrc\texon\t25\t35\t.\t+\t.\tID=gex2;Parent=g1\n",
        "c1\tsrc\texon\t5\t15\t.\t+\t.\tID=pex1;Parent=pg1\n",
        "c1\tsrc\texon\t25\t35\t.\t+\t.\tID=pex2;Parent=pg1\n",
        "c1\tsrc\texon\t10\t20\t.\t-\t.\tID=c;Parent=t2\n",
        "c1\tsrc\texon\t31\t40\t.\t-\t.\tID=d;Parent=t2\n",
        "c2\tsrc\texon\t100\t110\t.\t+\t.\tID=e;Parent=t1\n",
    );
    let labels = read_splice_sites_from(&mut Cursor::new(raw.as_bytes()), "mem").unwrap();
    let mut exp = HashMap::new();
    exp.insert(
        ("c1".into(), Strand::Plus),
        SiteLabels {
            donors: vec![20],
            acceptors: vec![28],
            introns: vec![8],
            exons: vec![],
            genes: 1,
        },
    );
    exp.insert(
        ("c1".into(), Strand::Minus),
        SiteLabels {
            donors: vec![28],
            acceptors: vec![20],
            introns: vec![8],
            exons: vec![],
            genes: 1,
        },
    );
    assert_eq!(labels, exp);

    let p = temp_path("unit.gff3");
    std::fs::write(&p, raw).unwrap();
    assert_eq!(read_splice_sites(&p).unwrap(), exp);
    let _ = std::fs::remove_file(&p);
}

#[test]
fn unit_write_bed_and_io_gzip() {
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
    write_bed_to(&mut buf, &sites, "mem").unwrap();
    let text = String::from_utf8(buf).unwrap();
    assert_eq!(
        text,
        "c1\t2\t4\tdonor\t0.950000\t+\nc1\t10\t12\tacceptor\t.\t-\n"
    );

    let bed_p = temp_path("unit.bed");
    write_bed(&bed_p, &sites).unwrap();
    assert_eq!(std::fs::read_to_string(&bed_p).unwrap(), text);
    let _ = std::fs::remove_file(&bed_p);

    for suffix in ["io.txt", "io.txt.gz"] {
        let p = temp_path(suffix);
        with_writer(&p, |w, _| writeln!(w, "hello").map_err(|e| e.to_string())).unwrap();
        let s = with_reader(&p, |r, _| {
            let mut out = String::new();
            r.read_to_string(&mut out).map_err(|e| e.to_string())?;
            Ok(out)
        })
        .unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(s, "hello\n");
    }
}

#[test]
fn unit_wavelet_extractor_hand_calculated() {
    assert_eq!(map_base(0, 0), [1.0, 0.0]);
    assert_eq!(map_base(0, 1), [0.0, 1.0]);
    assert_eq!(map_base(1, 3), [0.0, 1.0]);
    assert_eq!(map_base(2, 2), [0.0, 1.0]);
    assert_eq!(map_base(0, 4), [0.0, 0.0]);

    let cfg = WaveletConfig {
        scales: vec![4],
        cycles: vec![0, 1],
    };
    assert_eq!(cfg.max_window(), 4);
    assert_eq!(cfg.valid_pairs(), vec![(4, 0), (4, 1)]);
    assert!(cfg.validate().is_ok());
    assert!(
        WaveletConfig {
            scales: vec![2],
            cycles: vec![0],
        }
        .validate()
        .is_err()
    );
    assert!(
        WaveletConfig {
            scales: vec![4, 4],
            cycles: vec![0],
        }
        .validate()
        .is_err()
    );

    let ext = new_extractor(cfg).unwrap();
    assert_eq!(ext.dim(), 12);
    let seq = PackedSeq::from_codes(&[0, 0, 0, 0, 0]);
    let mut out = vec![0.0; 12];
    ext.extract_chunk(&seq, 1, 1, Strand::Plus, &mut out);
    assert!((out[0] - 2.0).abs() < 1e-12);
    assert!(out[1].abs() < 1e-12);
    assert!(out[2].abs() < 1e-12);
    assert!(out[3].abs() < 1e-12);

    let seq_odd = PackedSeq::from_codes(&[0, 1, 2, 3, 0]);
    let e3 = new_extractor(WaveletConfig {
        scales: vec![3],
        cycles: vec![0],
    })
    .unwrap();
    let e34 = new_extractor(WaveletConfig {
        scales: vec![3, 4],
        cycles: vec![0],
    })
    .unwrap();
    let (mut o3, mut o34) = (vec![0.0; e3.dim()], vec![0.0; e34.dim()]);
    e3.extract_chunk(&seq_odd, 1, 1, Strand::Plus, &mut o3);
    e34.extract_chunk(&seq_odd, 1, 1, Strand::Plus, &mut o34);
    assert!((o3[0] - o34[0]).abs() < 1e-12);
    assert!((o3[1] - o34[1]).abs() < 1e-12);
}

#[test]
fn unit_parse_cli_and_default_output() {
    let train = parse_cli_from([
        "surf", "--train", "g.fa", "-g", "t.gff3", "-o", "m", "--scales", "4,8", "--cycles", "0,1",
    ])
    .unwrap();
    match train {
        CliCommand::Train(a) => {
            assert_eq!(a.wavelet.scales, vec![4, 8]);
            assert_eq!(a.wavelet.cycles, vec![0, 1]);
        }
        CliCommand::Predict(_) => panic!("expected train"),
    }
    let def = parse_cli_from(["surf", "--train", "g.fa", "-g", "t.gff3"]).unwrap();
    match def {
        CliCommand::Train(a) => {
            assert_eq!(a.wavelet.scales, DEFAULT_SCALES.to_vec());
            assert_eq!(a.wavelet.cycles, DEFAULT_CYCLES.to_vec());
        }
        CliCommand::Predict(_) => panic!("expected train"),
    }
    let mc = WaveletConfig {
        scales: vec![4, 8],
        cycles: vec![0, 1],
    };
    assert_eq!(
        WaveletOverrides::default()
            .resolve_for_model(Some(&mc))
            .unwrap(),
        mc
    );
    assert!(
        WaveletOverrides {
            scales: Some(vec![8]),
            cycles: None,
        }
        .resolve_for_model(Some(&mc))
        .is_err()
    );
    assert!(parse_cli_from(["surf", "g.fa"]).is_err());
    assert!(parse_cli_from(["surf", "g.fa", "--model", "m", "-w", "2"]).is_err());
    assert!(parse_cli_from(["surf", "g.fa", "--model", "m", "--threshold", "1.5"]).is_err());
    assert!(
        parse_cli_from([
            "surf",
            "--train",
            "g.fa",
            "-g",
            "t.gff3",
            "--threshold",
            "0.1"
        ])
        .is_err()
    );
    match parse_cli_from(["surf", "g.fa", "--model", "m"]).unwrap() {
        CliCommand::Predict(a) => assert_eq!(a.threshold, 0.5),
        CliCommand::Train(_) => panic!("expected predict"),
    }
    match parse_cli_from(["surf", "g.fa", "--model", "m", "--threshold", "0.1"]).unwrap() {
        CliCommand::Predict(a) => assert_eq!(a.threshold, 0.1),
        CliCommand::Train(_) => panic!("expected predict"),
    }
    assert_eq!(
        default_output(Path::new("/tmp/a.fasta.gz"), ".surf.bed"),
        PathBuf::from("/tmp/a.surf.bed")
    );
}

#[test]
fn unit_nn_trainer_model_and_store() {
    let cfg = WaveletConfig {
        scales: vec![4, 6],
        cycles: vec![0, 1, 2],
    };
    let ext = new_extractor(cfg.clone()).unwrap();
    let dna = b"CCGCCGGTAAGTTTTTTTTTTTCAGCCGCCG";
    let codes: Vec<u8> = dna.iter().map(|&b| base_code(b)).collect();
    let seq = PackedSeq::from_codes(&codes);
    let labels = SiteLabels {
        donors: vec![6],
        acceptors: vec![23],
        introns: vec![17],
        exons: vec![],
        genes: 1,
    };
    let model = Model::train(
        &[TrainingContig {
            seq: &seq,
            strand: Strand::Plus,
            labels: &labels,
        }],
        &ext,
    );
    assert_eq!(model.wavelet_config(), &cfg);
    let plus_sites = model.predict_strand("chr1", &seq, Strand::Plus, &ext, 0.5);
    assert!(
        plus_sites
            .iter()
            .any(|s| s.kind == SpliceSiteKind::Donor && s.pos == 6)
    );
    assert!(
        plus_sites
            .iter()
            .any(|s| s.kind == SpliceSiteKind::Acceptor && s.pos == 23)
    );
    let unpaired: Vec<u8> = b"CCGCCGGTAAGTTTTTTTTTTTTTTTTTTTT"
        .iter()
        .map(|&b| base_code(b))
        .collect();
    assert!(
        model
            .predict_strand(
                "chr1",
                &PackedSeq::from_codes(&unpaired),
                Strand::Plus,
                &ext,
                0.5,
            )
            .is_empty()
    );

    let rc_codes: Vec<u8> = codes.iter().rev().map(|&c| complement_code(c)).collect();
    let rc_seq = PackedSeq::from_codes(&rc_codes);
    let md = dna.len() - 2 - 6;
    let ma = dna.len() - 2 - 23;
    let minus_sites = model.predict_strand("chr1", &rc_seq, Strand::Minus, &ext, 0.5);
    assert!(
        minus_sites
            .iter()
            .any(|s| s.kind == SpliceSiteKind::Donor && s.pos == md)
    );
    assert!(
        minus_sites
            .iter()
            .any(|s| s.kind == SpliceSiteKind::Acceptor && s.pos == ma)
    );

    let minus_model = Model::train(
        &[TrainingContig {
            seq: &rc_seq,
            strand: Strand::Minus,
            labels: &SiteLabels {
                donors: vec![md],
                acceptors: vec![ma],
                introns: vec![17],
                exons: vec![],
                genes: 1,
            },
        }],
        &ext,
    );
    let rev_plus = minus_model.predict_strand("chr1", &seq, Strand::Plus, &ext, 0.5);
    assert_eq!(rev_plus.len(), plus_sites.len());
    for (a, b) in rev_plus.iter().zip(&plus_sites) {
        assert_eq!((a.pos, a.strand, a.kind), (b.pos, b.strand, b.kind));
        assert!((a.score - b.score).abs() < 1e-6);
    }

    let empty_model = Model::train(
        &[TrainingContig {
            seq: &seq,
            strand: Strand::Plus,
            labels: &SiteLabels::default(),
        }],
        &ext,
    );
    assert!(
        empty_model
            .predict_strand("chr1", &seq, Strand::Plus, &ext, 0.5)
            .is_empty()
    );

    let const_seq = PackedSeq::from_codes(&[0; 1000]);
    let flat_model = Model::train(
        &[TrainingContig {
            seq: &const_seq,
            strand: Strand::Plus,
            labels: &SiteLabels {
                donors: vec![500],
                acceptors: vec![],
                introns: vec![],
                exons: vec![],
                genes: 0,
            },
        }],
        &ext,
    );
    assert!(
        flat_model
            .predict_strand("flat", &const_seq, Strand::Plus, &ext, 0.5)
            .is_empty()
    );

    for suffix in ["nn.surf.model", "nn.surf.model.gz"] {
        let p = temp_path(suffix);
        model.save(&p).unwrap();
        let loaded = Model::load(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(loaded.wavelet_config(), &cfg);
        assert_eq!(
            loaded.predict_strand("chr1", &seq, Strand::Plus, &ext, 0.5),
            plus_sites
        );
    }

    let bad_p = temp_path("bad.surf.model");
    std::fs::write(&bad_p, "corrupt\n").unwrap();
    assert!(Model::load(&bad_p).is_err());
    std::fs::write(&bad_p, "surf-cnn\nscales=4\n").unwrap();
    assert!(Model::load(&bad_p).is_err());
    let _ = std::fs::remove_file(&bad_p);
}
