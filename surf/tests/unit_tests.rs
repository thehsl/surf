use std::collections::HashMap;
use std::f64::consts::FRAC_1_SQRT_2;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ndarray::{arr1, arr2};
use num_complex::Complex64;
use surf::annotate::{ModelStore, SpliceModel, SpliceTrainer, TrainingContig};
use surf::bed::{write_bed, write_bed_to};
use surf::gff3::{read_splice_sites, read_splice_sites_from};
use surf::glm::{
    FeatureStandardizer, GlmHead, GlmModel, GlmModelStore, GlmTrainer, MatrixSource,
    StandardizedSource, binary_cross_entropy, cholesky_solve, f1_optimal_threshold,
    fit_head_from_source, fit_head_matrix, sigmoid, streaming_f1_optimal_threshold,
};
use surf::io::{
    CliCommand, TextReader, TextWriter, WaveletOverrides, default_output, parse_cli_from,
};
use surf::mapping::ComplexMapping;
use surf::pipeline::{PredictPipeline, TrainPipeline};
use surf::seq::{
    Genome, PackedSeq, Strand, base_code, complement_code, read_fasta, read_fasta_from,
};
use surf::site::{PredictedSpliceSite, SiteLabels, SpliceSiteKind, num_site_positions};
use surf::wavelet::{
    DEFAULT_CYCLES, DEFAULT_RECEIVE, DEFAULT_SCALES, FeatureExtractor, SiteFeatures, WaveletConfig,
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

    let odd_seq = PackedSeq::from_codes(&[0, 1, 2, 3, 4, 2, 1]);
    let expected_full = [0u8, 1, 2, 3, 4, 2, 1];
    let mut buf = Vec::new();
    for start in 0..=odd_seq.len() {
        for end in start..=odd_seq.len() {
            odd_seq.unpack_range(start, end, &mut buf);
            assert_eq!(buf.as_slice(), &expected_full[start..end]);

            odd_seq.unpack_revcomp_range(start, end, &mut buf);
            let exp_rc: Vec<u8> = expected_full[start..end]
                .iter()
                .rev()
                .map(|&c| complement_code(c))
                .collect();
            assert_eq!(buf, exp_rc);
        }
    }
    odd_seq.unpack_range(5, 2, &mut buf);
    assert!(buf.is_empty());
    odd_seq.unpack_revcomp_range(2, 99, &mut buf);
    assert_eq!(
        buf,
        expected_full[2..]
            .iter()
            .rev()
            .map(|&c| complement_code(c))
            .collect::<Vec<_>>()
    );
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
    assert_eq!(SpliceSiteKind::Donor.as_bed_name(), "donor");
    assert_eq!(SpliceSiteKind::Acceptor.as_bed_name(), "acceptor");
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
fn unit_complex_mapping_parse_and_as_str() {
    assert_eq!(ComplexMapping::parse("mk"), Some(ComplexMapping::Mk));
    assert_eq!(ComplexMapping::parse("ws"), Some(ComplexMapping::Ws));
    assert_eq!(ComplexMapping::parse("ry"), Some(ComplexMapping::Ry));
    assert_eq!(ComplexMapping::parse("ortho"), None);
    assert_eq!(ComplexMapping::parse("all"), None);
    assert_eq!(ComplexMapping::parse("none"), None);
    assert_eq!(ComplexMapping::Mk.as_str(), "MK");
    assert_eq!(ComplexMapping::Ws.as_str(), "WS");
    assert_eq!(ComplexMapping::Ry.as_str(), "RY");
    for c in 0..4u8 {
        assert_eq!(
            ComplexMapping::Ws.map_base(complement_code(c)),
            -ComplexMapping::Ws.map_base(c)
        );
    }
}

#[test]
fn unit_wavelet_config() {
    let def = WaveletConfig::default();
    assert_eq!(def.scales, DEFAULT_SCALES.to_vec());
    assert_eq!(def.cycles, DEFAULT_CYCLES.to_vec());
    assert_eq!(def.receive, DEFAULT_RECEIVE);
    assert_eq!(def.max_window(), *DEFAULT_SCALES.iter().max().unwrap());
    assert_eq!(def.mapping, ComplexMapping::Ws);
    let expected_pairs = DEFAULT_SCALES
        .iter()
        .flat_map(|&w| DEFAULT_CYCLES.iter().filter(move |&&m| m <= w / 2))
        .count();
    assert_eq!(def.valid_pairs().len(), expected_pairs);
    assert_eq!(def.dim(), expected_pairs * 2);
    assert!(def.validate().is_ok());

    let mixed = WaveletConfig {
        scales: vec![3, 4],
        cycles: vec![0, 1, 2],
        mapping: ComplexMapping::Ws,
        receive: 3,
    };
    assert_eq!(
        mixed.valid_pairs(),
        vec![(3, 0), (3, 1), (4, 0), (4, 1), (4, 2)]
    );
    assert_eq!(mixed.dim(), 30);
    assert!(mixed.validate().is_ok());

    assert!(
        WaveletConfig {
            scales: vec![],
            cycles: vec![1],
            mapping: ComplexMapping::Mk,
            receive: 1,
        }
        .validate()
        .is_err()
    );
    assert!(
        WaveletConfig {
            scales: vec![2],
            cycles: vec![1],
            mapping: ComplexMapping::Mk,
            receive: 1,
        }
        .validate()
        .is_err()
    );
    assert!(
        WaveletConfig {
            scales: vec![4],
            cycles: vec![],
            mapping: ComplexMapping::Mk,
            receive: 1,
        }
        .validate()
        .is_err()
    );
    assert!(
        WaveletConfig {
            scales: vec![4],
            cycles: vec![3],
            mapping: ComplexMapping::Mk,
            receive: 1,
        }
        .validate()
        .is_err()
    );
    assert!(
        WaveletConfig {
            scales: vec![4],
            cycles: vec![1],
            mapping: ComplexMapping::Mk,
            receive: 0,
        }
        .validate()
        .is_err()
    );
    assert!(
        WaveletConfig {
            scales: vec![4],
            cycles: vec![1],
            mapping: ComplexMapping::Mk,
            receive: 2,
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
    let def_cfg = WaveletConfig::default();
    let expected_def_dim = def_cfg.valid_pairs().len() * 2;
    let def_ext = WaveletExtractor::new(def_cfg).unwrap();
    assert_eq!(def_ext.dim(), expected_def_dim);

    let mk_ext = WaveletExtractor::new(WaveletConfig {
        scales: vec![4],
        cycles: vec![1],
        mapping: ComplexMapping::Mk,
        receive: 1,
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
        mapping: ComplexMapping::Mk,
        receive: 1,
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
        mapping: ComplexMapping::Mk,
        receive: 1,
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
    for pos in 0..3 {
        let mut single = vec![0.0; 2];
        mk_ext.extract_site(&gact, pos, Strand::Plus, &mut single);
        for (a, b) in strand_all.site(pos).iter().zip(&single) {
            assert!((a - b).abs() < 1e-12, "pos={pos}: {a} vs {b}");
        }
    }
    for (a, b) in pos_batch.site(0).iter().zip(strand_all.site(0)) {
        assert!((a - b).abs() < 1e-12);
    }
    for (a, b) in pos_batch.site(1).iter().zip(strand_all.site(2)) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn unit_wavelet_extract_chunk_matches_direct() {
    fn direct_extract_site(
        seq: &PackedSeq,
        cfg: &WaveletConfig,
        site_pos: usize,
        strand: Strand,
    ) -> Vec<f64> {
        let max_w = cfg.max_window();
        let center = max_w / 2 - 1;
        let mut out = Vec::new();
        for (w, m) in cfg.valid_pairs() {
            let psi = cycle_wavelet(w, m).unwrap();
            let offset = (max_w - w) / 2;
            let mut acc = Complex64::new(0.0, 0.0);
            for (k, p) in psi.iter().enumerate() {
                acc += cfg.mapping.map_base(seq.site_window_code(
                    site_pos,
                    center,
                    offset + k,
                    strand,
                )) * p.conj();
            }
            out.push(acc.re);
            out.push(acc.im);
        }
        out
    }

    let dna = b"NNACGTACGTTTAGCNACCGGTTACGTACGTACGTAAGTCGGCATGCNNNACGT";
    let codes: Vec<u8> = dna.iter().map(|&b| base_code(b)).collect();
    let seq = PackedSeq::from_codes(&codes);
    let n_sites = num_site_positions(seq.len());
    for mapping in [ComplexMapping::Mk, ComplexMapping::Ws, ComplexMapping::Ry] {
        let cfg = WaveletConfig {
            scales: vec![3, 4, 5, 6, 16],
            cycles: vec![0, 1, 2],
            mapping,
            receive: 1,
        };
        let ext = WaveletExtractor::new(cfg.clone()).unwrap();
        let dim = ext.dim();
        for strand in [Strand::Plus, Strand::Minus] {
            let full = ext.extract_strand(&seq, strand);
            assert_eq!(full.num_sites(), n_sites);
            for pos in 0..n_sites {
                let expected = direct_extract_site(&seq, &cfg, pos, strand);
                for (c, (&got, &exp)) in full.site(pos).iter().zip(&expected).enumerate() {
                    assert!(
                        (got - exp).abs() < 1e-11,
                        "mapping={mapping:?} strand={strand:?} pos={pos} col={c}: {got} vs {exp}"
                    );
                }
            }

            let mut sub = vec![0.0; 13 * dim];
            ext.extract_chunk(&seq, 7, 13, strand, &mut sub);
            for r in 0..13 {
                let expected = direct_extract_site(&seq, &cfg, 7 + r, strand);
                for (c, (&got, &exp)) in sub[r * dim..(r + 1) * dim]
                    .iter()
                    .zip(&expected)
                    .enumerate()
                {
                    assert!(
                        (got - exp).abs() < 1e-11,
                        "sub mapping={mapping:?} strand={strand:?} r={r} col={c}: {got} vs {exp}"
                    );
                }
            }
        }
    }
}

#[test]
fn unit_read_splice_sites_from_and_file() {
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
    let labels = read_splice_sites_from(&mut Cursor::new(raw.as_bytes()), "mem").unwrap();
    assert_eq!(labels.len(), 2);
    assert_eq!(
        labels[&("c1".to_owned(), Strand::Plus)],
        SiteLabels {
            donors: vec![10, 28],
            acceptors: vec![18, 32],
        }
    );
    assert_eq!(
        labels[&("c1".to_owned(), Strand::Minus)],
        SiteLabels {
            donors: vec![18],
            acceptors: vec![10],
        }
    );

    let path = temp_path("unit_labels.gff3");
    std::fs::write(&path, raw).unwrap();
    let from_file = read_splice_sites(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(from_file, labels);
}

#[test]
fn unit_math_primitives_hand_calculated() {
    assert!((sigmoid(0.0) - 0.5).abs() < 1e-12);
    assert!((sigmoid(3.0_f64.ln()) - 0.75).abs() < 1e-12);
    assert!((sigmoid(-(3.0_f64.ln())) - 0.25).abs() < 1e-12);
    assert!((sigmoid(100.0) - 1.0).abs() < 1e-12);
    assert!(sigmoid(-100.0) >= 0.0 && sigmoid(-100.0) < 1e-12);

    assert!((binary_cross_entropy(0.0, true) - 2.0_f64.ln()).abs() < 1e-12);
    assert!((binary_cross_entropy(0.0, false) - 2.0_f64.ln()).abs() < 1e-12);
    assert!((binary_cross_entropy(3.0_f64.ln(), false) - 4.0_f64.ln()).abs() < 1e-12);
    assert!(binary_cross_entropy(100.0, true).abs() < 1e-12);
    assert!((binary_cross_entropy(-100.0, true) - 100.0).abs() < 1e-9);

    let probs = [0.9, 0.8, 0.7, 0.4, 0.1];
    let labels = [true, false, true, false, false];
    assert!((f1_optimal_threshold(&probs, &labels) - 0.7).abs() < 1e-12);

    let tied_probs = [0.8, 0.8, 0.3];
    let tied_labels = [true, false, true];
    assert!((f1_optimal_threshold(&tied_probs, &tied_labels) - 0.3).abs() < 1e-12);

    let no_pos = [0.9, 0.2];
    let no_pos_labels = [false, false];
    assert!((f1_optimal_threshold(&no_pos, &no_pos_labels) - 0.5).abs() < 1e-12);

    let a2 = arr2(&[[4.0, 2.0], [2.0, 5.0]]);
    let b2 = arr1(&[8.0, 11.0]);
    let x2 = cholesky_solve(a2.view(), b2.view()).unwrap();
    assert!((x2[0] - 9.0 / 8.0).abs() < 1e-12);
    assert!((x2[1] - 7.0 / 4.0).abs() < 1e-12);

    let a3 = arr2(&[
        [4.0, 12.0, -16.0],
        [12.0, 37.0, -43.0],
        [-16.0, -43.0, 98.0],
    ]);
    let b3 = arr1(&[-20.0, -43.0, 192.0]);
    let x3 = cholesky_solve(a3.view(), b3.view()).unwrap();
    assert!((x3[0] - 1.0).abs() < 1e-12);
    assert!((x3[1] - 2.0).abs() < 1e-12);
    assert!((x3[2] - 3.0).abs() < 1e-12);

    let not_pd = arr2(&[[1.0, 2.0], [2.0, 1.0]]);
    assert!(cholesky_solve(not_pd.view(), arr1(&[1.0, 1.0]).view()).is_err());
    assert!(cholesky_solve(a2.view(), arr1(&[1.0]).view()).is_err());
}

#[test]
fn unit_streaming_f1_threshold_matches_exact() {
    let cases: Vec<(Vec<f64>, Vec<bool>)> = vec![
        (
            vec![0.9, 0.8, 0.7, 0.4, 0.1],
            vec![true, false, true, false, false],
        ),
        (vec![0.8, 0.8, 0.3], vec![true, false, true]),
        (vec![0.5, 0.5, 0.5], vec![true, false, true]),
        (vec![0.9, 0.2], vec![false, false]),
        (
            vec![
                -10.0, -8.5, -3.2, -3.2, -1.0, 0.0, 0.2, 0.5, 1.5, 1.5, 2.1, 4.0, 6.0,
            ],
            vec![
                true, false, false, true, false, false, true, false, true, false, true, true, false,
            ],
        ),
    ];
    for (vals, labels) in cases {
        let total_pos = labels.iter().filter(|&&y| y).count();
        let min_pos = vals
            .iter()
            .zip(&labels)
            .filter_map(|(&v, &y)| y.then_some(v))
            .fold(f64::INFINITY, f64::min);
        let max_pos = vals
            .iter()
            .zip(&labels)
            .filter_map(|(&v, &y)| y.then_some(v))
            .fold(f64::NEG_INFINITY, f64::max);
        let expected = f1_optimal_threshold(&vals, &labels);
        let got = streaming_f1_optimal_threshold(total_pos, min_pos, max_pos, |emit| {
            for (&v, &y) in vals.iter().zip(&labels) {
                emit(v, y);
            }
        });
        assert!((got - expected).abs() < 1e-12, "got {got} vs {expected}");
    }
}

#[test]
fn unit_feature_standardizer_hand_calculated() {
    let raw = arr2(&[[-1.0, 5.0, 0.0], [1.0, 5.0, 4.0]]);
    let std = FeatureStandardizer::from_matrix(raw.view());
    assert_eq!(std.input_dim(), 3);
    assert_eq!(std.active_dim(), 2);
    assert_eq!(std.active_cols(), &[0, 2]);
    assert!((std.means()[0] - 0.0).abs() < 1e-12);
    assert!((std.means()[1] - 2.0).abs() < 1e-12);
    assert!((std.inv_stds()[0] - 1.0).abs() < 1e-12);
    assert!((std.inv_stds()[1] - 0.5).abs() < 1e-12);

    let z = std.transform_batch(raw.view());
    assert_eq!(z.dim(), (2, 2));
    assert!((z[(0, 0)] - (-1.0)).abs() < 1e-12);
    assert!((z[(0, 1)] - (-1.0)).abs() < 1e-12);
    assert!((z[(1, 0)] - 1.0).abs() < 1e-12);
    assert!((z[(1, 1)] - 1.0).abs() < 1e-12);

    let flat_raw: Vec<f64> = raw.iter().copied().collect();
    let mut z_into = arr2(&[[0.0; 2]]);
    std.transform_into(&flat_raw, 2, &mut z_into);
    assert_eq!(z_into, z);

    assert!(FeatureStandardizer::new(3, vec![0], vec![0.0, 1.0], vec![1.0]).is_err());
    assert!(FeatureStandardizer::new(3, vec![3], vec![0.0], vec![1.0]).is_err());
    assert!(FeatureStandardizer::new(3, vec![2, 1], vec![0.0, 0.0], vec![1.0, 1.0]).is_err());
    assert!(FeatureStandardizer::new(3, vec![0], vec![0.0], vec![0.0]).is_err());
}

#[test]
fn unit_glm_head_hand_calculated() {
    let params = [0.5, 2.0, -1.0];
    let head = GlmHead::from_params(2, &params, 0.4).unwrap();
    assert_eq!(head.active_dim(), 2);
    assert!((head.bias() - 0.5).abs() < 1e-12);
    assert!((head.threshold() - 0.4).abs() < 1e-12);
    assert_eq!(head.to_params(), params);

    let z1 = arr2(&[[1.0, 3.0]]);
    let logits1 = head.logits_batch(z1.view());
    assert!((logits1[0] - (-0.5)).abs() < 1e-12);
    let probs1 = head.probs_batch(z1.view());
    assert!((probs1[0] - sigmoid(-0.5)).abs() < 1e-12);

    let z_batch = arr2(&[[1.2, -0.7], [-0.5, 1.5], [0.3, 0.4]]);
    let labels = [true, false, true];
    let eps = 1e-6;
    let base_params = vec![-0.3, 0.8, -0.4];
    let (_, grad) = GlmHead::loss_and_grad_batch(2, &base_params, z_batch.view(), &labels);
    for k in 0..base_params.len() {
        let mut p_plus = base_params.clone();
        let mut p_minus = base_params.clone();
        p_plus[k] += eps;
        p_minus[k] -= eps;
        let (l_plus, _) = GlmHead::loss_and_grad_batch(2, &p_plus, z_batch.view(), &labels);
        let (l_minus, _) = GlmHead::loss_and_grad_batch(2, &p_minus, z_batch.view(), &labels);
        let num_grad = (l_plus - l_minus) / (2.0 * eps);
        assert!(
            (grad[k] - num_grad).abs() < 1e-7,
            "grad[{k}]={} vs num={num_grad}",
            grad[k]
        );
    }

    assert!(GlmHead::from_params(2, &[0.0, 1.0], 0.5).is_err());
    assert!(GlmHead::from_params(1, &[0.0, f64::NAN], 0.5).is_err());
}

#[test]
fn unit_fit_head_linear_separable_and_degenerate() {
    let z_lin = arr2(&[[-2.0], [-1.5], [-1.0], [1.0], [1.5], [2.0]]);
    let y_lin = [false, false, false, true, true, true];
    let src = MatrixSource::new(z_lin.view(), &y_lin);
    assert_eq!(src.total_sites(), 6);
    assert_eq!(src.num_positives(), 3);
    let head = fit_head_from_source(1, &src, 100);
    let probs = head.probs_batch(z_lin.view());
    for (i, &expected) in y_lin.iter().enumerate() {
        assert_eq!(probs[i] >= head.threshold(), expected);
    }

    let head_zero = fit_head_matrix(z_lin.view(), &[false; 6], 50);
    for p in head_zero.probs_batch(z_lin.view()) {
        assert!(p < head_zero.threshold());
    }
    let head_all = fit_head_matrix(z_lin.view(), &[true; 6], 50);
    for p in head_all.probs_batch(z_lin.view()) {
        assert!(p >= head_all.threshold());
    }
}

#[test]
fn unit_glm_trainer_model_and_store() {
    let cfg = WaveletConfig {
        scales: vec![4, 6],
        cycles: vec![0, 1, 2],
        mapping: ComplexMapping::Ws,
        receive: 3,
    };
    let ext = WaveletExtractor::new(cfg.clone()).unwrap();
    let dna = b"CCGCCGGTAAGTTTTTTTTTTTCAGCCGCCG";
    let codes: Vec<u8> = dna.iter().map(|&b| base_code(b)).collect();
    let seq = PackedSeq::from_codes(&codes);
    let labels = SiteLabels {
        donors: vec![6],
        acceptors: vec![23],
    };
    let trainer = GlmTrainer::with_max_iters(120);
    let model = trainer.train(
        &[TrainingContig {
            seqid: "chr1",
            seq: &seq,
            strand: Strand::Plus,
            labels: &labels,
        }],
        &ext,
    );
    assert_eq!(model.wavelet_config(), Some(&cfg));
    let plus_sites = model.predict_strand("chr1", &seq, Strand::Plus, &ext);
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

    let rc_codes: Vec<u8> = codes.iter().rev().map(|&c| complement_code(c)).collect();
    let rc_seq = PackedSeq::from_codes(&rc_codes);
    let minus_sites = model.predict_strand("chr1", &rc_seq, Strand::Minus, &ext);
    let expected_minus_donor = dna.len() - 2 - 6;
    let expected_minus_acc = dna.len() - 2 - 23;
    assert!(
        minus_sites
            .iter()
            .any(|s| s.kind == SpliceSiteKind::Donor && s.pos == expected_minus_donor)
    );
    assert!(
        minus_sites
            .iter()
            .any(|s| s.kind == SpliceSiteKind::Acceptor && s.pos == expected_minus_acc)
    );

    let minus_labels = SiteLabels {
        donors: vec![expected_minus_donor],
        acceptors: vec![expected_minus_acc],
    };
    let minus_model = trainer.train(
        &[TrainingContig {
            seqid: "chr1",
            seq: &rc_seq,
            strand: Strand::Minus,
            labels: &minus_labels,
        }],
        &ext,
    );
    let minus_trained_plus_sites = minus_model.predict_strand("chr1", &seq, Strand::Plus, &ext);
    assert_eq!(minus_trained_plus_sites.len(), plus_sites.len());
    for (a, b) in minus_trained_plus_sites.iter().zip(&plus_sites) {
        assert_eq!(
            (a.seqid.as_str(), a.pos, a.strand, a.kind),
            (b.seqid.as_str(), b.pos, b.strand, b.kind)
        );
        assert!((a.score - b.score).abs() < 1e-12);
    }

    for suffix in ["glm.surf.model", "glm.surf.model.gz"] {
        let model_path = temp_path(suffix);
        GlmModelStore.save(model.as_ref(), &model_path).unwrap();
        let loaded = GlmModelStore.load(&model_path).unwrap();
        let _ = std::fs::remove_file(&model_path);
        assert_eq!(loaded.wavelet_config(), Some(&cfg));
        let loaded_sites = loaded.predict_strand("chr1", &seq, Strand::Plus, &ext);
        assert_eq!(loaded_sites, plus_sites);
    }

    let bad_path = temp_path("corrupt.surf.model");
    std::fs::write(&bad_path, "corrupt\n").unwrap();
    assert!(GlmModelStore.load(&bad_path).is_err());
    let _ = std::fs::remove_file(&bad_path);
    assert!(
        GlmModelStore
            .load_from(&mut Cursor::new(&b"surf-glm-v1\nscales=4\n"[..]), "mem")
            .is_err()
    );

    let bad_std = FeatureStandardizer::new(2, vec![0], vec![0.0], vec![1.0]).unwrap();
    let h = GlmHead::from_params(1, &[0.0, 1.0], 0.5).unwrap();
    assert!(GlmModel::new(cfg, bad_std, h.clone(), h).is_err());
}

#[test]
fn unit_write_bed() {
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
        concat!(
            "c1\t2\t4\tdonor\t0.950000\t+\n",
            "c1\t10\t12\tacceptor\t.\t-\n",
        )
    );

    let path = temp_path("unit_out.bed");
    write_bed(&path, &sites).unwrap();
    let disk = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(disk, text);
}

#[test]
fn unit_wavelet_receive_tiling() {
    let dna = b"ACGTACGTTTAGCACCGGTTACGTACGTAAGTCGGCATGCACGTACGT";
    let codes: Vec<u8> = dna.iter().map(|&b| base_code(b)).collect();
    let seq = PackedSeq::from_codes(&codes);
    let n_sites = num_site_positions(seq.len());
    let base_cfg = WaveletConfig {
        scales: vec![3, 4, 6],
        cycles: vec![0, 1, 2],
        mapping: ComplexMapping::Ws,
        receive: 1,
    };
    let tiled_cfg = WaveletConfig {
        scales: vec![3, 4, 6],
        cycles: vec![0, 1, 2],
        mapping: ComplexMapping::Ws,
        receive: 3,
    };
    let base_ext = WaveletExtractor::new(base_cfg).unwrap();
    let tiled_ext = WaveletExtractor::new(tiled_cfg).unwrap();
    let bdim = base_ext.dim();
    let step = 6isize;
    assert_eq!(tiled_ext.dim(), bdim * 3);

    for strand in [Strand::Plus, Strand::Minus] {
        let base_all = base_ext.extract_strand(&seq, strand);
        let tiled_all = tiled_ext.extract_strand(&seq, strand);
        for pos in 0..n_sites {
            let row = tiled_all.site(pos);
            for (tile, rel) in [-1isize, 0, 1].into_iter().enumerate() {
                let target_pos = match strand {
                    Strand::Plus => pos as isize + rel * step,
                    Strand::Minus => pos as isize - rel * step,
                };
                if target_pos >= 0 && (target_pos as usize) < n_sites {
                    let expected = base_all.site(target_pos as usize);
                    let got = &row[tile * bdim..(tile + 1) * bdim];
                    for (c, (&a, &b)) in got.iter().zip(expected).enumerate() {
                        assert!(
                            (a - b).abs() < 1e-11,
                            "strand={strand:?} pos={pos} tile={tile} col={c}: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }

    let rc_codes: Vec<u8> = codes.iter().rev().map(|&c| complement_code(c)).collect();
    let rc_seq = PackedSeq::from_codes(&rc_codes);
    let minus_all = tiled_ext.extract_strand(&seq, Strand::Minus);
    let plus_rc_all = tiled_ext.extract_strand(&rc_seq, Strand::Plus);
    for pos in 0..n_sites {
        let rc_pos = n_sites - 1 - pos;
        for (c, (&a, &b)) in minus_all
            .site(pos)
            .iter()
            .zip(plus_rc_all.site(rc_pos))
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1e-11,
                "revcomp invariance pos={pos} col={c}: {a} vs {b}"
            );
        }
    }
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
        "--receive",
        "3",
    ])
    .unwrap();
    match train {
        CliCommand::Train(args) => {
            assert_eq!(args.fasta, PathBuf::from("genome.fa"));
            assert_eq!(args.gff, PathBuf::from("truth.gff3"));
            assert_eq!(args.output, Some(PathBuf::from("out.model")));
            assert_eq!(args.wavelet.scales, vec![3, 4, 16]);
            assert_eq!(args.wavelet.cycles, vec![0, 1, 2]);
            assert_eq!(args.wavelet.mapping, ComplexMapping::Mk);
            assert_eq!(args.wavelet.receive, 3);
        }
        CliCommand::Predict(_) => panic!("expected train command"),
    }

    let train_def = parse_cli_from(["surf", "--train", "genome.fa", "-g", "truth.gff3"]).unwrap();
    match train_def {
        CliCommand::Train(args) => {
            assert_eq!(args.wavelet.scales, DEFAULT_SCALES.to_vec());
            assert_eq!(args.wavelet.cycles, DEFAULT_CYCLES.to_vec());
            assert_eq!(args.wavelet.mapping, ComplexMapping::Ws);
            assert_eq!(args.wavelet.receive, DEFAULT_RECEIVE);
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
        "out.bed",
    ])
    .unwrap();
    match predict {
        CliCommand::Predict(args) => {
            assert_eq!(args.fasta, PathBuf::from("genome.fa"));
            assert_eq!(args.model, PathBuf::from("out.model"));
            assert_eq!(args.output, Some(PathBuf::from("out.bed")));
            assert_eq!(args.overrides.scales, Some(vec![8]));
            assert_eq!(args.overrides.cycles, None);
            assert_eq!(args.overrides.mapping, None);
            assert_eq!(args.overrides.receive, None);
        }
        CliCommand::Train(_) => panic!("expected predict command"),
    }

    let model_cfg = WaveletConfig {
        scales: vec![4, 8],
        cycles: vec![0, 1],
        mapping: ComplexMapping::Mk,
        receive: 3,
    };
    assert_eq!(
        WaveletOverrides::default()
            .resolve_for_model(Some(&model_cfg))
            .unwrap(),
        model_cfg
    );
    assert!(
        WaveletOverrides {
            scales: Some(vec![8]),
            cycles: None,
            mapping: None,
            receive: None,
        }
        .resolve_for_model(Some(&model_cfg))
        .is_err()
    );
    assert!(
        WaveletOverrides {
            scales: None,
            cycles: None,
            mapping: Some(ComplexMapping::Ws),
            receive: None,
        }
        .resolve_for_model(Some(&model_cfg))
        .is_err()
    );
    assert!(
        WaveletOverrides {
            scales: None,
            cycles: None,
            mapping: None,
            receive: Some(5),
        }
        .resolve_for_model(Some(&model_cfg))
        .is_err()
    );

    assert!(parse_cli_from(["surf"]).is_err());
    assert!(parse_cli_from(["surf", "genome.fa"]).is_err());
    assert!(parse_cli_from(["surf", "--train", "a.fa"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "-g", "truth.gff3"]).is_err());
    assert!(parse_cli_from(["surf", "--train", "a.fa", "-g", "t.gff3", "--model", "m"]).is_err());
    assert!(parse_cli_from(["surf", "--train", "a.fa", "-g", "t.gff3", "--degree", "2"]).is_err());
    assert!(
        parse_cli_from(["surf", "a.fa", "--model", "m", "--scales", "3,4", "-w", "8"]).is_err()
    );
    assert!(parse_cli_from(["surf", "a.fa", "--model", "m", "-w", "2"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--model", "m", "--scales", "2,4"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--model", "m", "--scales", ""]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--model", "m", "--cycles", ""]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--model", "m", "-w", "4", "--cycles", "3"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--model", "m", "--window-fn", "hann"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--model", "m", "-m", "ortho"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--model", "m", "-m", "all"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--model", "m", "-m", "BAD"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--model", "m", "-v"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--model", "m", "--receive", "0"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--model", "m", "--receive", "2"]).is_err());
    assert!(parse_cli_from(["surf", "a.fa", "--model", "m", "--unknown"]).is_err());

    assert_eq!(
        default_output(Path::new("/tmp/test.fasta.gz"), ".surf.bed"),
        PathBuf::from("/tmp/test.surf.bed")
    );
    assert_eq!(
        default_output(Path::new("chr1.fa"), ".surf.model"),
        PathBuf::from("chr1.surf.model")
    );
}

#[test]
fn unit_train_and_predict_pipelines_run_genome() {
    struct RecordingTrainer {
        seen: Mutex<Vec<(String, Strand, usize, usize)>>,
    }

    impl SpliceTrainer for RecordingTrainer {
        fn train(
            &self,
            contigs: &[TrainingContig<'_>],
            _extractor: &dyn FeatureExtractor,
        ) -> Box<dyn SpliceModel> {
            let mut guard = self.seen.lock().unwrap();
            for c in contigs {
                guard.push((
                    c.seqid.to_owned(),
                    c.strand,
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

    struct DummyStore;

    impl ModelStore for DummyStore {
        fn save(&self, _model: &dyn SpliceModel, _path: &Path) -> Result<(), String> {
            Ok(())
        }

        fn load(&self, _path: &Path) -> Result<Box<dyn SpliceModel>, String> {
            Ok(Box::new(StubModel))
        }
    }

    let extractor = WaveletExtractor::new(WaveletConfig {
        scales: vec![4],
        cycles: vec![1],
        mapping: ComplexMapping::Mk,
        receive: 1,
    })
    .unwrap();
    let trainer = RecordingTrainer {
        seen: Mutex::new(Vec::new()),
    };
    let store = DummyStore;
    let train_pipeline = TrainPipeline::new(&extractor, &trainer, &store);

    let mut genome = Genome::new();
    genome.insert("c2".into(), PackedSeq::from_codes(&[0, 0, 0, 0]));
    genome.insert("c1".into(), PackedSeq::from_codes(&[0, 2, 1, 1, 3]));
    let mut labels = HashMap::new();
    labels.insert(
        ("c1".into(), Strand::Plus),
        SiteLabels {
            donors: vec![1],
            acceptors: vec![2],
        },
    );
    labels.insert(
        ("c2".into(), Strand::Minus),
        SiteLabels {
            donors: vec![2],
            acceptors: vec![1],
        },
    );

    let (model, train_summary) = train_pipeline.run_genome(&genome, &labels);
    assert_eq!(
        *trainer.seen.lock().unwrap(),
        vec![
            ("c1".to_owned(), Strand::Plus, 1, 1),
            ("c1".to_owned(), Strand::Minus, 0, 0),
            ("c2".to_owned(), Strand::Plus, 0, 0),
            ("c2".to_owned(), Strand::Minus, 1, 1),
        ]
    );
    assert_eq!(train_summary.contigs, 2);
    assert_eq!(train_summary.total_bp, 9);
    assert_eq!(train_summary.donors, 2);
    assert_eq!(train_summary.acceptors, 2);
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
