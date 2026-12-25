use std::f64::consts::FRAC_1_SQRT_2;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use num_complex::Complex64;
use surf::annotate::{CoarseAnnotation, CompressedAnnotator, PlaceholderAnnotator};
use surf::gff3::{compute_cds_phases, write_gff3, write_gff3_to};
use surf::io::{TextReader, TextWriter, default_output, parse_cli_from};
use surf::mapping::{BaseMapper, ComplexMapping, MappingMode, ortho_base};
use surf::pipeline::AnnotationPipeline;
use surf::restore::{AnnotationRestorer, PlaceholderRestorer, PredictedGene};
use surf::seq::{
    Genome, PackedSeq, Strand, base_code, complement_code, read_fasta, read_fasta_from, revcomp,
};
use surf::wavelet::{
    CompressedSequence, DEFAULT_SCALES, GenomeCompressor, WaveletCompressor, WaveletConfig,
    WindowFn, one_cycle_wavelet,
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
    assert_eq!(seq.window_code(1, 3, 0, false), 1);
    assert_eq!(seq.window_code(1, 3, 2, false), 3);
    assert_eq!(seq.window_code(1, 3, 0, true), 0);
    assert_eq!(seq.window_code(1, 3, 2, true), 2);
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
    assert_eq!(def.max_window(), 128);
    assert_eq!(def.hop, 64);
    assert_eq!(def.window_fn, WindowFn::Boxcar);
    assert_eq!(def.mapping, MappingMode::All);
    assert!(def.validate().is_ok());

    assert!(
        WaveletConfig {
            scales: vec![],
            hop: 1,
            window_fn: WindowFn::Boxcar,
            mapping: MappingMode::Mk,
        }
        .validate()
        .is_err()
    );
    assert!(
        WaveletConfig {
            scales: vec![1],
            hop: 1,
            window_fn: WindowFn::Boxcar,
            mapping: MappingMode::Mk,
        }
        .validate()
        .is_err()
    );
    assert!(
        WaveletConfig {
            scales: vec![2],
            hop: 1,
            window_fn: WindowFn::Hann,
            mapping: MappingMode::Mk,
        }
        .validate()
        .is_err()
    );
    assert!(
        WaveletConfig {
            scales: vec![4],
            hop: 0,
            window_fn: WindowFn::Boxcar,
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
fn unit_compressed_sequence_accessors() {
    let cs = CompressedSequence {
        seqid: "c1".into(),
        bp_len: 8,
        window: 4,
        hop: 4,
        dim: 2,
        frames: vec![1.0, 2.0, 3.0, 4.0],
    };
    assert_eq!(cs.num_frames(), 2);
    assert_eq!(cs.frame(0), &[1.0, 2.0]);
    assert_eq!(cs.frame(1), &[3.0, 4.0]);
    assert!((cs.compression_ratio() - 4.0).abs() < 1e-12);

    let empty = CompressedSequence {
        seqid: "c2".into(),
        bp_len: 2,
        window: 4,
        hop: 4,
        dim: 2,
        frames: Vec::new(),
    };
    assert_eq!(empty.num_frames(), 0);
    assert_eq!(empty.compression_ratio(), 0.0);
}

#[test]
fn unit_wavelet_compressor_hand_calculated() {
    let seq = PackedSeq::from_codes(&[0, 1, 2, 3]);
    let mk_comp = WaveletCompressor::new(WaveletConfig {
        scales: vec![4],
        hop: 4,
        window_fn: WindowFn::Boxcar,
        mapping: MappingMode::Mk,
    })
    .unwrap();
    assert_eq!(mk_comp.dim(), 2);
    assert_eq!(mk_comp.frame_count(3), 0);
    assert_eq!(mk_comp.frame_count(4), 1);
    assert_eq!(mk_comp.frame_count(9), 2);
    let mut out = vec![0.0; 2];
    mk_comp.transform_window(&seq, 0, false, &mut out);
    for (a, b) in out.iter().zip([-FRAC_1_SQRT_2, FRAC_1_SQRT_2]) {
        assert!((a - b).abs() < 1e-12, "got {a}, expected {b}");
    }

    let ac = PackedSeq::from_codes(&[0, 1]);
    let all_comp = WaveletCompressor::new(WaveletConfig {
        scales: vec![2],
        hop: 2,
        window_fn: WindowFn::Boxcar,
        mapping: MappingMode::All,
    })
    .unwrap();
    assert_eq!(all_comp.dim(), 6);
    let mut all_out = vec![0.0; 6];
    all_comp.transform_window(&ac, 0, false, &mut all_out);
    let expected_all = [0.0, -0.5, 0.0, 0.5, 0.0, -FRAC_1_SQRT_2];
    for (a, b) in all_out.iter().zip(expected_all) {
        assert!((a - b).abs() < 1e-12, "got {a}, expected {b}");
    }

    let multi = WaveletCompressor::new(WaveletConfig {
        scales: vec![2, 4],
        hop: 1,
        window_fn: WindowFn::Boxcar,
        mapping: MappingMode::Mk,
    })
    .unwrap();
    assert_eq!(multi.dim(), 4);
    let compressed = multi.compress_contig("c1", &seq, false);
    assert_eq!(compressed.num_frames(), 1);
    let expected_s2 = [-FRAC_1_SQRT_2, FRAC_1_SQRT_2];
    for (a, b) in compressed.frame(0)[..2].iter().zip(expected_s2) {
        assert!((a - b).abs() < 1e-12, "got {a}, expected {b}");
    }
    for (a, b) in compressed.frame(0)[2..]
        .iter()
        .zip([-FRAC_1_SQRT_2, FRAC_1_SQRT_2])
    {
        assert!((a - b).abs() < 1e-12, "got {a}, expected {b}");
    }

    let rc_seq = PackedSeq::from_codes(&revcomp(&[0, 1, 2, 3]));
    let mut rev_out = vec![0.0; 2];
    let mut exp_rev = vec![0.0; 2];
    mk_comp.transform_window(&seq, 0, true, &mut rev_out);
    mk_comp.transform_window(&rc_seq, 0, false, &mut exp_rev);
    for (a, b) in rev_out.iter().zip(exp_rev) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn unit_placeholder_annotator_and_restorer() {
    let cs = CompressedSequence {
        seqid: "chr1".into(),
        bp_len: 16,
        window: 4,
        hop: 4,
        dim: 12,
        frames: vec![0.0; 48],
    };
    let coarse = PlaceholderAnnotator.annotate(&cs);
    assert_eq!(
        coarse,
        CoarseAnnotation {
            seqid: "chr1".into(),
            bp_len: 16,
            window: 4,
            hop: 4,
            frame_count: 4,
        }
    );
    let seq = PackedSeq::from_codes(&[0; 16]);
    let genes = PlaceholderRestorer.restore(&seq, &coarse);
    assert!(genes.is_empty());
}

#[test]
fn unit_compute_cds_phases_and_write_gff3() {
    assert_eq!(
        compute_cds_phases(&[(1, 4), (10, 14)], Strand::Plus),
        vec![0, 2]
    );
    assert_eq!(
        compute_cds_phases(&[(1, 4), (10, 14)], Strand::Minus),
        vec![1, 0]
    );

    let genes = vec![PredictedGene {
        seqid: "c1".into(),
        strand: Strand::Plus,
        cds: vec![(1, 4), (10, 14)],
    }];
    let mut buf = Vec::new();
    write_gff3_to(&mut buf, "surf", &genes, "mem").unwrap();
    let text = String::from_utf8(buf).unwrap();
    assert!(text.starts_with("##gff-version 3\n"));
    assert!(text.contains("c1\tsurf\tgene\t1\t14\t.\t+\t.\tID=g1\n"));
    assert!(text.contains("c1\tsurf\tCDS\t1\t4\t.\t+\t0\tID=t1.CDS.1;Parent=t1\n"));
    assert!(text.contains("c1\tsurf\tCDS\t10\t14\t.\t+\t2\tID=t1.CDS.2;Parent=t1\n"));

    let path = temp_path("unit_out.gff3");
    write_gff3(&path, "surf", &genes).unwrap();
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
            "4,8,16",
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
    assert_eq!(args.wavelet.scales, vec![4, 8, 16]);
    assert_eq!(args.wavelet.hop, 8);
    assert_eq!(args.wavelet.window_fn, WindowFn::Hann);
    assert_eq!(args.wavelet.mapping, MappingMode::Mk);
    assert!(args.verbose);

    let with_hop =
        parse_cli_from(["genome.fa", "-w=8", "--hop=4", "-o", "out.gff3"], "usage").unwrap();
    assert_eq!(with_hop.wavelet.scales, vec![8]);
    assert_eq!(with_hop.wavelet.hop, 4);
    assert_eq!(with_hop.wavelet.window_fn, WindowFn::Boxcar);
    assert_eq!(with_hop.output, Some(PathBuf::from("out.gff3")));

    assert!(parse_cli_from(Vec::<String>::new(), "usage").is_err());
    assert!(parse_cli_from(["a.fa", "b.fa"], "usage").is_err());
    assert!(parse_cli_from(["a.fa", "-w", "1"], "usage").is_err());
    assert!(parse_cli_from(["a.fa", "--scales", ""], "usage").is_err());
    assert!(parse_cli_from(["a.fa", "--hop", "0"], "usage").is_err());
    assert!(parse_cli_from(["a.fa", "--window-fn", "bad"], "usage").is_err());
    assert!(parse_cli_from(["a.fa", "-m", "BAD"], "usage").is_err());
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
fn unit_annotation_pipeline_run_genome() {
    struct StubRestorer;
    impl AnnotationRestorer for StubRestorer {
        fn restore(&self, _seq: &PackedSeq, coarse: &CoarseAnnotation) -> Vec<PredictedGene> {
            vec![PredictedGene {
                seqid: coarse.seqid.clone(),
                strand: Strand::Plus,
                cds: vec![(1, coarse.bp_len as i64)],
            }]
        }
    }

    let compressor = WaveletCompressor::new(WaveletConfig {
        scales: vec![4],
        hop: 4,
        window_fn: WindowFn::Boxcar,
        mapping: MappingMode::Mk,
    })
    .unwrap();
    let annotator = PlaceholderAnnotator;
    let restorer = StubRestorer;
    let pipeline = AnnotationPipeline::new(&compressor, &annotator, &restorer);

    let mut genome = Genome::new();
    genome.insert(
        "c1".into(),
        PackedSeq::from_codes(&[0, 1, 2, 3, 0, 1, 2, 3]),
    );
    let (genes, summary) = pipeline.run_genome(&genome);
    assert_eq!(summary.contigs, 1);
    assert_eq!(summary.total_bp, 8);
    assert_eq!(summary.total_frames, 2);
    assert_eq!(summary.dim, 2);
    assert_eq!(summary.genes, 1);
    assert_eq!(genes.len(), 1);
    assert_eq!(genes[0].cds, vec![(1, 8)]);
}
