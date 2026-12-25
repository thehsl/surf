use std::f64::consts::FRAC_1_SQRT_2;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use num_complex::Complex64;
use surf::annotate::{PlaceholderModel, PlaceholderTrainer, SpliceModel, SpliceTrainer};
use surf::gff3::{write_gff3, write_gff3_to};
use surf::io::{TextReader, TextWriter, default_output, parse_cli_from};
use surf::mapping::{BaseMapper, ComplexMapping, MappingMode, ortho_base};
use surf::pipeline::SplicePipeline;
use surf::seq::{
    Genome, PackedSeq, Strand, base_code, complement_code, read_fasta, read_fasta_from, revcomp,
};
use surf::site::{PredictedSpliceSite, SpliceSiteKind, num_site_positions};
use surf::wavelet::{
    DEFAULT_SCALES, FeatureExtractor, SiteFeatures, WaveletConfig, WaveletExtractor, WindowFn,
    one_cycle_wavelet,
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
fn unit_strand_parse_and_as_str() {
    assert_eq!(Strand::parse("+"), Some(Strand::Plus));
    assert_eq!(Strand::parse("-"), Some(Strand::Minus));
    assert_eq!(Strand::parse("."), None);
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
fn unit_revcomp() {
    assert_eq!(revcomp(&[0, 1, 2, 3, 4]), vec![4, 0, 1, 2, 3]);
    assert_eq!(revcomp(&[0, 0, 1]), vec![2, 3, 3]);
    assert_eq!(revcomp(&[]), Vec::<u8>::new());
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
fn unit_complex_mapping_parse_and_map_base() {
    assert_eq!(ComplexMapping::parse("mk"), Some(ComplexMapping::Mk));
    assert_eq!(ComplexMapping::parse("WS"), Some(ComplexMapping::Ws));
    assert_eq!(ComplexMapping::parse("Ry"), Some(ComplexMapping::Ry));
    assert_eq!(ComplexMapping::parse("bad"), None);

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
fn unit_base_mapper_map_slice() {
    let mapped = ComplexMapping::Mk.map_slice(&[0, 1, 2, 3, 4]);
    assert_eq!(
        mapped,
        vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(-1.0, 0.0),
            Complex64::new(0.0, 1.0),
            Complex64::new(0.0, -1.0),
            Complex64::new(0.0, 0.0),
        ]
    );
}

#[test]
fn unit_mapping_mode_and_ortho_base() {
    assert_eq!(MappingMode::parse("mk"), Some(MappingMode::Mk));
    assert_eq!(MappingMode::parse("ws"), Some(MappingMode::Ws));
    assert_eq!(MappingMode::parse("ry"), Some(MappingMode::Ry));
    assert_eq!(MappingMode::parse("all"), Some(MappingMode::All));
    assert_eq!(MappingMode::parse("none"), None);

    assert_eq!(MappingMode::Mk.as_complex(), Some(ComplexMapping::Mk));
    assert_eq!(MappingMode::Ws.as_complex(), Some(ComplexMapping::Ws));
    assert_eq!(MappingMode::Ry.as_complex(), Some(ComplexMapping::Ry));
    assert_eq!(MappingMode::All.as_complex(), None);

    assert_eq!(MappingMode::Mk.channels(), 1);
    assert_eq!(MappingMode::All.channels(), 3);

    assert_eq!(ortho_base(0), [FRAC_1_SQRT_2, 0.0, 0.5]);
    assert_eq!(ortho_base(1), [0.0, FRAC_1_SQRT_2, -0.5]);
    assert_eq!(ortho_base(2), [0.0, -FRAC_1_SQRT_2, -0.5]);
    assert_eq!(ortho_base(3), [-FRAC_1_SQRT_2, 0.0, 0.5]);
    assert_eq!(ortho_base(4), [0.0, 0.0, 0.0]);
    assert_eq!(ortho_base(9), [0.0, 0.0, 0.0]);
}

#[test]
fn unit_wavelet_config_and_window_fn() {
    assert_eq!(WindowFn::parse("boxcar"), Some(WindowFn::Boxcar));
    assert_eq!(WindowFn::parse("HANN"), Some(WindowFn::Hann));
    assert_eq!(WindowFn::parse("bad"), None);
    assert_eq!(WindowFn::Boxcar.as_str(), "boxcar");
    assert_eq!(WindowFn::Hann.as_str(), "hann");

    let def = WaveletConfig::default();
    assert_eq!(def.scales, DEFAULT_SCALES.to_vec());
    assert_eq!(def.scales, vec![3, 4, 16, 64]);
    assert_eq!(def.max_window(), 64);
    assert_eq!(def.window_fn, WindowFn::Boxcar);
    assert_eq!(def.mapping, MappingMode::All);
    assert!(def.validate().is_ok());

    assert!(
        WaveletConfig {
            scales: vec![],
            window_fn: WindowFn::Boxcar,
            mapping: MappingMode::Mk,
        }
        .validate()
        .is_err()
    );
    assert!(
        WaveletConfig {
            scales: vec![2],
            window_fn: WindowFn::Boxcar,
            mapping: MappingMode::Mk,
        }
        .validate()
        .is_err()
    );
    assert!(
        WaveletConfig {
            scales: vec![2, 4],
            window_fn: WindowFn::Hann,
            mapping: MappingMode::Mk,
        }
        .validate()
        .is_err()
    );
}

#[test]
fn unit_one_cycle_wavelet_hand_calculated() {
    let w4 = one_cycle_wavelet(4, WindowFn::Boxcar).unwrap();
    assert_eq!(w4.len(), 4);
    let q = FRAC_1_SQRT_2 / 2.0;
    let expected = [
        Complex64::new(-q, q),
        Complex64::new(q, q),
        Complex64::new(q, -q),
        Complex64::new(-q, -q),
    ];
    for (a, b) in w4.iter().zip(expected) {
        assert!((a - b).norm() < 1e-12, "got {a}, expected {b}");
    }
    let sum: Complex64 = w4.iter().copied().sum();
    assert!(sum.norm() < 1e-12);
    let norm_sq: f64 = w4.iter().map(|z| z.norm_sqr()).sum();
    assert!((norm_sq - 1.0).abs() < 1e-12);

    let w4_hann = one_cycle_wavelet(4, WindowFn::Hann).unwrap();
    let sum_h: Complex64 = w4_hann.iter().copied().sum();
    assert!(sum_h.norm() < 1e-12);
    let norm_h: f64 = w4_hann.iter().map(|z| z.norm_sqr()).sum();
    assert!((norm_h - 1.0).abs() < 1e-12);

    assert!(one_cycle_wavelet(1, WindowFn::Boxcar).is_err());
    assert!(one_cycle_wavelet(2, WindowFn::Hann).is_err());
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
fn unit_wavelet_extractor_hand_calculated_and_non_canonical_masking() {
    let mk_ext = WaveletExtractor::new(WaveletConfig {
        scales: vec![4],
        window_fn: WindowFn::Boxcar,
        mapping: MappingMode::Mk,
    })
    .unwrap();
    assert_eq!(mk_ext.dim(), 2);

    let canonical = PackedSeq::from_codes(&[0, 2, 3, 1]);
    let non_canonical_gc = PackedSeq::from_codes(&[0, 2, 1, 1]);
    let non_canonical_at = PackedSeq::from_codes(&[0, 0, 3, 1]);
    let non_canonical_tt = PackedSeq::from_codes(&[0, 3, 3, 1]);
    for seq in [
        &canonical,
        &non_canonical_gc,
        &non_canonical_at,
        &non_canonical_tt,
    ] {
        let mut out = vec![0.0; 2];
        mk_ext.extract_site(seq, 1, Strand::Plus, &mut out);
        for (a, b) in out.iter().zip([0.0, -FRAC_1_SQRT_2]) {
            assert!((a - b).abs() < 1e-12, "got {a}, expected {b}");
        }
    }

    let all_ext = WaveletExtractor::new(WaveletConfig {
        scales: vec![4],
        window_fn: WindowFn::Boxcar,
        mapping: MappingMode::All,
    })
    .unwrap();
    assert_eq!(all_ext.dim(), 6);
    let mut all_out = vec![0.0; 6];
    all_ext.extract_site(&canonical, 1, Strand::Plus, &mut all_out);
    let expected_all = [-0.25, -0.25, -0.25, 0.25, 0.0, -FRAC_1_SQRT_2 / 2.0];
    for (a, b) in all_out.iter().zip(expected_all) {
        assert!((a - b).abs() < 1e-12, "got {a}, expected {b}");
    }

    let gact = PackedSeq::from_codes(&[2, 0, 1, 3]);
    let rc_gact = PackedSeq::from_codes(&revcomp(&[2, 0, 1, 3]));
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
fn unit_placeholder_trainer_and_model() {
    let ext = WaveletExtractor::new(WaveletConfig {
        scales: vec![4],
        window_fn: WindowFn::Boxcar,
        mapping: MappingMode::Mk,
    })
    .unwrap();
    let seq = PackedSeq::from_codes(&[0, 1, 2, 3]);
    let model = PlaceholderTrainer.fit(&[("chr1", &seq)], &ext);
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
    let args = parse_cli_from(
        [
            "genome.fa",
            "--scales",
            "3,4,16",
            "-m",
            "MK",
            "--window-fn",
            "hann",
            "-v",
        ],
        "usage",
    )
    .unwrap();
    assert_eq!(args.fasta, PathBuf::from("genome.fa"));
    assert_eq!(args.output, None);
    assert_eq!(args.wavelet.scales, vec![3, 4, 16]);
    assert_eq!(args.wavelet.window_fn, WindowFn::Hann);
    assert_eq!(args.wavelet.mapping, MappingMode::Mk);
    assert!(args.verbose);

    let simple = parse_cli_from(["genome.fa", "-w=8", "-o", "out.gff3"], "usage").unwrap();
    assert_eq!(simple.wavelet.scales, vec![8]);
    assert_eq!(simple.wavelet.window_fn, WindowFn::Boxcar);
    assert_eq!(simple.output, Some(PathBuf::from("out.gff3")));

    assert!(parse_cli_from(Vec::<String>::new(), "usage").is_err());
    assert!(parse_cli_from(["a.fa", "b.fa"], "usage").is_err());
    assert!(parse_cli_from(["a.fa", "-w", "2"], "usage").is_err());
    assert!(parse_cli_from(["a.fa", "--scales", "2,4"], "usage").is_err());
    assert!(parse_cli_from(["a.fa", "--scales", ""], "usage").is_err());
    assert!(parse_cli_from(["a.fa", "--window-fn", "bad"], "usage").is_err());
    assert!(parse_cli_from(["a.fa", "-m", "BAD"], "usage").is_err());
    assert!(parse_cli_from(["a.fa", "--no-mask-site"], "usage").is_err());
    assert!(parse_cli_from(["a.fa", "--hop", "4"], "usage").is_err());
    assert!(parse_cli_from(["a.fa", "--unknown"], "usage").is_err());

    assert_eq!(
        default_output(Path::new("/tmp/test.fasta.gz"), ".surf.gff3"),
        PathBuf::from("/tmp/test.surf.gff3")
    );
    assert_eq!(
        default_output(Path::new("chr1.fa"), ".surf.gff3"),
        PathBuf::from("chr1.surf.gff3")
    );
}

#[test]
fn unit_splice_pipeline_plus_fit_and_dual_strand_scan() {
    struct RecordingModel {
        calls: Mutex<Vec<(String, Strand, usize)>>,
    }

    impl SpliceModel for RecordingModel {
        fn predict_strand(
            &self,
            seqid: &str,
            seq: &PackedSeq,
            strand: Strand,
            extractor: &dyn FeatureExtractor,
        ) -> Vec<PredictedSpliceSite> {
            let feats = extractor.extract_strand(seq, strand);
            self.calls
                .lock()
                .unwrap()
                .push((seqid.to_owned(), strand, feats.num_sites()));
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

    struct RecordingTrainer {
        fit_contigs: Mutex<Vec<String>>,
    }

    impl SpliceTrainer for RecordingTrainer {
        fn fit(
            &self,
            plus_contigs: &[(&str, &PackedSeq)],
            _extractor: &dyn FeatureExtractor,
        ) -> Box<dyn SpliceModel> {
            let mut guard = self.fit_contigs.lock().unwrap();
            for &(id, _) in plus_contigs {
                guard.push(id.to_owned());
            }
            Box::new(RecordingModel {
                calls: Mutex::new(Vec::new()),
            })
        }
    }

    let extractor = WaveletExtractor::new(WaveletConfig {
        scales: vec![4],
        window_fn: WindowFn::Boxcar,
        mapping: MappingMode::Mk,
    })
    .unwrap();
    let trainer = RecordingTrainer {
        fit_contigs: Mutex::new(Vec::new()),
    };
    let pipeline = SplicePipeline::new(&extractor, &trainer);

    let mut genome = Genome::new();
    genome.insert("c2".into(), PackedSeq::from_codes(&[0, 0, 0, 0]));
    genome.insert("c1".into(), PackedSeq::from_codes(&[0, 2, 1, 1, 3]));
    let (sites, summary) = pipeline.run_genome(&genome);

    assert_eq!(
        *trainer.fit_contigs.lock().unwrap(),
        vec!["c1".to_owned(), "c2".to_owned()]
    );
    assert_eq!(summary.contigs, 2);
    assert_eq!(summary.total_bp, 9);
    assert_eq!(summary.scanned_sites, (4 + 3) * 2);
    assert_eq!(summary.window, 4);
    assert_eq!(summary.dim, 2);
    assert_eq!(summary.predicted_donors, 2);
    assert_eq!(summary.predicted_acceptors, 2);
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
