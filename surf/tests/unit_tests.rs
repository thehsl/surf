use std::collections::HashMap;
use std::io::Cursor;
use std::path::PathBuf;

use surf::bed::{write_bed, write_bed_to};
use surf::eval::{evaluate_splicing, format_eval_report};
use surf::gff3::{Span, Transcript, merge, parse_attributes, parse_gff3_from};
use surf::haar::{
    Complex64, HAAR_HALF_WIDTHS, HaarComponent, HaarIndex, HaarMode, INDEP_MAPS, MAPPINGS,
    SITE_FEAT_DIM, SITE_HAAR_HALF_WIDTHS, haar_dwt_scalogram,
};
use surf::io::{TextReader, TextWriter};
use surf::length::{N_LEN_BINS, bin_range, len_to_bin};
use surf::logreg::fit_logreg;
use surf::pair::MotifPairModel;
use surf::seq::{
    Genome, LUT, Motif2, Strand, TxSeqs, read_fasta, read_fasta_from, revcomp, to_genomic_interval,
    to_tx_interval,
};
use surf::site::{IndexedGenome, SiteFeatures, StrandView};
use surf::splice::{
    TranscriptPredictor, assign_locus_folds, predict_self, predict_transcripts, run_study,
    select_canonical_transcripts,
};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("surf_test_{}_{}", std::process::id(), name))
}

#[test]
fn test_seq_strand_motif_and_intervals() {
    let seq: Vec<u8> = b"ACGTNacgt".iter().map(|&b| LUT[b as usize]).collect();
    assert_eq!(seq, vec![0, 1, 2, 3, 4, 0, 1, 2, 3]);
    assert_eq!(revcomp(&[0, 1, 2, 3, 4]), vec![4, 0, 1, 2, 3]);
    assert_eq!(Strand::parse("+"), Some(Strand::Plus));
    assert_eq!(Strand::parse("-"), Some(Strand::Minus));
    assert_eq!(Strand::parse("."), None);
    assert_eq!(Motif2::at(&seq, 1).map(Motif2::index), Some(1));
    assert_eq!(Motif2::at(&seq, 4), None);

    for strand in [Strand::Plus, Strand::Minus] {
        let (ts, te) = to_tx_interval(120, 45, strand.code(), 1000);
        assert_eq!(to_genomic_interval(ts, te, strand.code(), 1000), (120, 164));
    }
}

#[test]
fn test_fasta_stream_and_gzip_roundtrip() {
    let mut mem = Cursor::new(&b">s1\nACGT\n"[..]);
    let g_mem = read_fasta_from(&mut mem, "mem").unwrap();
    assert!(g_mem.contains("s1"));
    assert_eq!(g_mem.sequence_regions(), vec![("s1".to_owned(), 4)]);

    let gz_path = temp_path("sample.fa.gz");
    {
        let mut tw = TextWriter::create(&gz_path).unwrap();
        writeln!(tw.writer(), ">chr2 second\nACGT ACGT\n>chr1 first\nttaaNN").unwrap();
        tw.finish().unwrap();
    }
    let genome = read_fasta(&gz_path).unwrap();
    let _ = std::fs::remove_file(&gz_path);
    assert_eq!(genome.order, vec!["chr2".to_owned(), "chr1".to_owned()]);
    assert_eq!(genome.seqs["chr2"], vec![0, 1, 2, 3, 0, 1, 2, 3]);
    assert_eq!(genome.seqs["chr1"], vec![3, 3, 0, 0, 4, 4]);
}

#[test]
fn test_gff3_stream_and_file_roundtrip() {
    assert_eq!(
        merge(&[(10, 20), (1, 5), (6, 9), (25, 30)]),
        vec![(1, 20), (25, 30)]
    );
    let attrs = parse_attributes("123ID=tx%201;Parent=gene%3A1;Note=hello%2Bworld");
    assert_eq!(attrs.get("ID").map(String::as_str), Some("tx 1"));
    assert_eq!(attrs.get("Parent").map(String::as_str), Some("gene:1"));

    let raw_gff = "##gff-version 3\n\
         chr1\tsrc\tgene\t1\t150\t.\t+\t.\tID=g1\n\
         chr1\tsrc\tmRNA\t1\t150\t.\t+\t.\tID=t1;Parent=g1\n\
         chr1\tsrc\tCDS\t1\t30\t.\t+\t0\tParent=t1\n\
         chr1\tsrc\tCDS\t60\t100\t.\t+\t0\tParent=t1\n\
         chr1\tsrc\tCDS\t120\t150\t.\t+\t0\tParent=t1\n\
         chr1\tsrc\tmRNA\t1\t150\t.\t+\t.\tID=t1b;Parent=g1\n\
         chr1\tsrc\tCDS\t1\t30\t.\t+\t0\tParent=t1b\n\
         chr1\tsrc\tCDS\t60\t150\t.\t+\t0\tParent=t1b\n\
         chr1\tsrc\tmRNA\t200\t250\t.\t-\t.\tID=t2;Parent=g2\n\
         chr1\tsrc\texon\t200\t250\t.\t-\t.\tParent=t2\n";
    let mut cur = Cursor::new(raw_gff.as_bytes());
    let trs = parse_gff3_from(&mut cur, "mem").unwrap();
    assert_eq!(trs.len(), 3);
    assert_eq!(trs[0].span, (1, 150));
    assert_eq!(trs[0].introns, vec![(31, 59), (101, 119)]);

    let mut buf = Vec::new();
    write_bed_to(&mut buf, &trs, "mem").unwrap();
    let bed_text = String::from_utf8(buf).unwrap();
    let expected = "chr1\t30\t59\tg1.intron1\n\
                    chr1\t100\t119\tg1.intron2\n";
    assert_eq!(bed_text, expected);

    let out_gz = temp_path("roundtrip.surf.bed.gz");
    write_bed(&out_gz, &trs).unwrap();
    let mut reader = TextReader::open(&out_gz).unwrap();
    let mut back = String::new();
    let mut line = String::new();
    while reader.reader().read_line(&mut line).unwrap() > 0 {
        back.push_str(&line);
        line.clear();
    }
    reader.finish().unwrap();
    let _ = std::fs::remove_file(&out_gz);
    assert_eq!(back, expected);
}

#[test]
fn test_length_bins_and_haar_masking() {
    for b in 0..N_LEN_BINS - 1 {
        let (lo, hi) = bin_range(b);
        assert_eq!(len_to_bin(lo), b);
        assert_eq!(len_to_bin(hi), b);
    }

    assert_eq!(HAAR_HALF_WIDTHS, &[1, 2, 4, 8, 16, 32]);
    assert_eq!(SITE_HAAR_HALF_WIDTHS, &[1, 2, 4, 8, 16, 32, 64]);
    assert_eq!(SITE_FEAT_DIM, 48);

    let all_n = vec![4u8; 100];
    let idx_n = HaarIndex::new(&all_n);
    let mut feat = [1.0f64; SITE_FEAT_DIM];
    idx_n.eval_site_features(50, &mut feat);
    assert!(feat.iter().all(|&v| v == 0.0));

    let mut seq_gt: Vec<u8> = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
        .iter()
        .map(|&b| LUT[b as usize])
        .collect();
    let mut seq_ag = seq_gt.clone();
    seq_gt[19] = LUT[b'G' as usize];
    seq_gt[20] = LUT[b'T' as usize];
    seq_ag[19] = LUT[b'A' as usize];
    seq_ag[20] = LUT[b'G' as usize];
    let (mut fg, mut fa) = ([0.0; SITE_FEAT_DIM], [0.0; SITE_FEAT_DIM]);
    HaarIndex::new(&seq_gt).eval_site_features(20, &mut fg);
    HaarIndex::new(&seq_ag).eval_site_features(20, &mut fa);
    for (a, b) in fg.iter().zip(&fa) {
        assert!((a - b).abs() < 1e-10);
    }

    let sample_seq: Vec<u8> = b"ATGGCCGAATTCCGTACGTAACGTNNTTGGCCAAGTACGTACGTACGTTTAGGCTAACCGGTT"
        .iter()
        .map(|&b| LUT[b as usize])
        .collect();
    let sample_idx = HaarIndex::new(&sample_seq);
    let specs: [(i64, i64, i64, i64, f64); 16] = [
        (-64, 0, 0, 64, 1.0),
        (-64, 0, 0, 64, -1.0),
        (-64, -32, -32, 0, -1.0),
        (-32, -16, -16, 0, -1.0),
        (-16, -8, -8, 0, -1.0),
        (-8, -4, -4, 0, -1.0),
        (-4, -2, -2, 0, -1.0),
        (-4, -3, -3, -2, -1.0),
        (-2, -1, -1, 0, -1.0),
        (0, 32, 32, 64, -1.0),
        (0, 16, 16, 32, -1.0),
        (0, 8, 8, 16, -1.0),
        (0, 4, 4, 8, -1.0),
        (0, 2, 2, 4, -1.0),
        (0, 1, 1, 2, -1.0),
        (2, 3, 3, 4, -1.0),
    ];
    for tx_pos in [1i64, 5, 25, sample_seq.len() as i64 - 1] {
        let mut got = [0.0f64; SITE_FEAT_DIM];
        sample_idx.eval_site_features(tx_pos, &mut got);
        let p0 = tx_pos - 1;
        let mut expected = [0.0f64; SITE_FEAT_DIM];
        for (wi, &(a0, a1, b0, b1, sign)) in specs.iter().enumerate() {
            let norm = 1.0 / ((a1 - a0 + b1 - b0) as f64).sqrt();
            let mut z = [Complex64::ZERO; 3];
            for (mi, &col) in INDEP_MAPS.iter().enumerate() {
                let mut acc = Complex64::ZERO;
                for off in a0..a1 {
                    let pos = if off < 0 { p0 + off } else { p0 + 2 + off };
                    if pos >= 0 && pos < sample_seq.len() as i64 {
                        acc = acc + MAPPINGS[sample_seq[pos as usize] as usize][col];
                    }
                }
                for off in b0..b1 {
                    let pos = if off < 0 { p0 + off } else { p0 + 2 + off };
                    if pos >= 0 && pos < sample_seq.len() as i64 {
                        acc = acc + MAPPINGS[sample_seq[pos as usize] as usize][col].scale(sign);
                    }
                }
                z[mi] = acc;
            }
            let base = wi * 3;
            expected[base] = z[2].re * std::f64::consts::FRAC_1_SQRT_2 * norm;
            expected[base + 1] = -z[2].im * std::f64::consts::FRAC_1_SQRT_2 * norm;
            expected[base + 2] = (z[0].re + z[1].re - z[2].re) * 0.5 * norm;
        }
        for (a, b) in got.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    let sig: Vec<Complex64> = sample_seq
        .iter()
        .map(|&c| MAPPINGS[c as usize][0])
        .collect();
    let sc_e = haar_dwt_scalogram(
        &sig,
        HAAR_HALF_WIDTHS,
        HaarComponent::Detail,
        HaarMode::Energy,
    );
    let sc_p = haar_dwt_scalogram(
        &sig,
        HAAR_HALF_WIDTHS,
        HaarComponent::Approx,
        HaarMode::Phase,
    );
    assert_eq!(sc_e.len(), sig.len() * HAAR_HALF_WIDTHS.len());
    assert_eq!(sc_p.len(), sig.len() * HAAR_HALF_WIDTHS.len());
    assert!(sc_e.iter().all(|&v| v >= 0.0));
}

#[test]
fn test_logreg_optimality() {
    let mut dna = Vec::new();
    for i in 0..400 {
        dna.extend_from_slice(if i % 4 == 0 {
            b"CCCCCCCCCCGTAAAAAAAAAA"
        } else {
            b"GGGGGGGGGGGTCCCCCCCCCC"
        });
    }
    let codes: Vec<u8> = dna.iter().map(|&b| LUT[b as usize]).collect();
    let mut pos = Vec::new();
    for i in 0..codes.len().saturating_sub(1) {
        if codes[i] == 2 && codes[i + 1] == 3 {
            pos.push((i + 1) as i64);
        }
    }
    let y: Vec<bool> = (0..pos.len()).map(|i| i % 4 == 0).collect();
    let idx = HaarIndex::new(&codes);
    let segments = [(&idx, pos.as_slice(), 0usize)];
    let mat = SiteFeatures {
        segments: &segments,
        n_samples: pos.len(),
    };
    let (mdl, post) = fit_logreg(&mat, &y, 1.0).unwrap();
    assert_eq!(post.len(), pos.len());
    let sum_resid: f64 = post
        .iter()
        .zip(&y)
        .map(|(&eta, &yi)| 1.0 / (1.0 + (-eta).exp()) - if yi { 1.0 } else { 0.0 })
        .sum();
    assert!(sum_resid.abs() < 1e-4 && mdl.b_eff.is_finite());
}

struct FixedPredictor(Span);

impl TranscriptPredictor for FixedPredictor {
    fn predict_introns(&self, _view: StrandView<'_>, _tx_span: Span) -> Vec<Span> {
        vec![self.0]
    }
}

#[test]
fn test_splice_study_predictor_trait_and_motif_filter() {
    let mut seq = Vec::new();
    let mut txs = Vec::new();
    let exon_body = b"GCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCC";
    let intron_body = b"ATATATATATATATATATATATATATATATATATATATATATATATATATATATATATAT";

    for g in 0..20 {
        let start = seq.len() as i64 + 1;
        seq.extend_from_slice(exon_body);
        seq.extend_from_slice(b"CAG");
        let i1_start = seq.len() as i64 + 1;
        seq.extend_from_slice(b"GTAAGT");
        seq.extend_from_slice(intron_body);
        seq.extend_from_slice(b"TTTTTTTCAG");
        let i1_end = seq.len() as i64;
        seq.extend_from_slice(exon_body);
        seq.extend_from_slice(b"CAG");
        let i2_start = seq.len() as i64 + 1;
        seq.extend_from_slice(b"GTAAGT");
        seq.extend_from_slice(intron_body);
        seq.extend_from_slice(b"TTTTTTTCAG");
        let i2_end = seq.len() as i64;
        seq.extend_from_slice(exon_body);
        let end = seq.len() as i64;
        seq.extend_from_slice(b"GGGGGGGGGGGGGGGGGGGG");

        txs.push(Transcript {
            seqid: "chr1".into(),
            strand: "+".into(),
            gid: format!("g{g}"),
            tid: format!("t{g}"),
            span: (start, end),
            introns: vec![(i1_start, i1_end), (i2_start, i2_end)],
        });
    }

    let codes: Vec<u8> = seq.iter().map(|&b| LUT[b as usize]).collect();
    let mut seqs = HashMap::new();
    seqs.insert("chr1".to_owned(), codes);
    let genome = Genome {
        order: vec!["chr1".to_owned()],
        seqs,
    };
    let tx_seqs = TxSeqs::new(&genome);
    let canon = select_canonical_transcripts(&txs);
    assert_eq!(canon.len(), 20);
    let folds = assign_locus_folds(&canon, 5);
    assert_eq!(folds.len(), 20);

    let rep = run_study(&txs, &tx_seqs);
    assert_eq!(rep.n_genes, 20);
    assert!(rep.intron.f1() >= 0.9, "intron F1 = {}", rep.intron.f1());
    assert!(rep.chain.f1() >= 0.9, "chain F1 = {}", rep.chain.f1());
    assert!(format_eval_report(&rep).contains("genes: 20"));

    let self_pred = predict_self(&txs, &tx_seqs);
    assert_eq!(self_pred.len(), 20);
    assert_eq!(self_pred[0].introns, txs[0].introns);

    let indexed = IndexedGenome::build(&txs[..1], &tx_seqs);
    let custom = predict_transcripts(&FixedPredictor((10, 25)), &txs[..1], &indexed);
    assert_eq!(custom[0].introns, vec![(10, 25)]);
    let ev = evaluate_splicing(&custom, &custom);
    assert_eq!(ev.intron.f1(), 1.0);

    let mut big_seq = vec![0u8; 20_000];
    big_seq[10] = 2;
    big_seq[11] = 3;
    big_seq[50] = 0;
    big_seq[51] = 2;
    big_seq[100] = 1;
    big_seq[101] = 1;
    big_seq[140] = 3;
    big_seq[141] = 3;
    let mut big_map = HashMap::new();
    big_map.insert("c".to_owned(), big_seq);
    let big_g = Genome {
        order: vec!["c".to_owned()],
        seqs: big_map,
    };
    let big_txs_seq = TxSeqs::new(&big_g);
    let mut many_txs = Vec::with_capacity(4001);
    for i in 0..4000 {
        many_txs.push(Transcript {
            seqid: "c".into(),
            strand: "+".into(),
            gid: format!("mg{i}"),
            tid: format!("mt{i}"),
            span: (1, 200),
            introns: vec![(11, 52)],
        });
    }
    many_txs.push(Transcript {
        seqid: "c".into(),
        strand: "+".into(),
        gid: "rare".into(),
        tid: "rare".into(),
        span: (1, 200),
        introns: vec![(101, 142)],
    });
    let big_idx = IndexedGenome::build(&many_txs, &big_txs_seq);
    let oriented: Vec<_> = many_txs.iter().filter_map(|t| t.orient(20_000)).collect();
    let mpm = MotifPairModel::fit(&oriented, &big_idx).unwrap();
    let gt = Motif2::from_codes(2, 3).unwrap();
    let ag = Motif2::from_codes(0, 2).unwrap();
    let cc = Motif2::from_codes(1, 1).unwrap();
    let tt = Motif2::from_codes(3, 3).unwrap();
    assert!(mpm.contains(gt, ag));
    assert!(!mpm.contains(cc, tt));
}
