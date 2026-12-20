use std::collections::HashMap;
use std::path::PathBuf;

use surfboard::gff3::{
    Transcript, build_output_records, merge, parse_attributes, parse_gff3, write_gff3,
};
use surfboard::haar::{
    HaarIndex, PAIR_FEAT_DIM, PAIR_HALF_WIDTHS, PAIR_SITE_DIM, SITE_FEAT_DIM, SITE_HALF_WIDTHS,
};
use surfboard::logreg::{SiteFeatures, fit_logreg};
use surfboard::seq::{
    Genome, LUT, TextWriter, TxSeqs, read_fasta, revcomp, to_genomic_interval, to_tx_interval,
};
use surfboard::splice::{
    assign_locus_folds, predict_self, run_study, select_canonical_transcripts,
};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("surfboard_test_{}_{}", std::process::id(), name))
}

#[test]
fn test_seq_basics_and_intervals() {
    let seq: Vec<u8> = b"ACGTNacgt".iter().map(|&b| LUT[b as usize]).collect();
    assert_eq!(seq, vec![0, 1, 2, 3, 4, 0, 1, 2, 3]);
    assert_eq!(revcomp(&[0, 1, 2, 3, 4]), vec![4, 0, 1, 2, 3]);
    for strand in [0u8, 1u8] {
        let (ts, te) = to_tx_interval(120, 45, strand, 1000);
        assert_eq!(to_genomic_interval(ts, te, strand, 1000), (120, 164));
    }
}

#[test]
fn test_fasta_and_gzip_roundtrip() {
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
fn test_gff3_intron_only_roundtrip() {
    assert_eq!(
        merge(&[(10, 20), (1, 5), (6, 9), (25, 30)]),
        vec![(1, 20), (25, 30)]
    );
    let attrs = parse_attributes("123ID=tx%201;Parent=gene%3A1;Note=hello%2Bworld");
    assert_eq!(attrs.get("ID").map(String::as_str), Some("tx 1"));
    assert_eq!(attrs.get("Parent").map(String::as_str), Some("gene:1"));

    let gff_path = temp_path("sample.gff3");
    std::fs::write(
        &gff_path,
        "##gff-version 3\n\
         chr1\tsrc\tgene\t1\t100\t.\t+\t.\tID=g1\n\
         chr1\tsrc\tmRNA\t1\t100\t.\t+\t.\tID=t1;Parent=g1\n\
         chr1\tsrc\tCDS\t1\t30\t.\t+\t0\tParent=t1\n\
         chr1\tsrc\tCDS\t60\t100\t.\t+\t0\tParent=t1\n",
    )
    .unwrap();
    let trs = parse_gff3(&gff_path).unwrap();
    let _ = std::fs::remove_file(&gff_path);
    assert_eq!(trs.len(), 1);
    assert_eq!(trs[0].span, (1, 100));
    assert_eq!(trs[0].introns, vec![(31, 59)]);

    let recs = build_output_records(&trs);
    assert_eq!(recs.len(), 2);
    assert_eq!(recs[0].feature, "transcript");
    assert_eq!(recs[1].feature, "intron");

    let out_gz = temp_path("roundtrip.surfboard.gff3.gz");
    write_gff3(&out_gz, &recs, &[("chr1".to_owned(), 100)]).unwrap();
    let back = parse_gff3(&out_gz).unwrap();
    let _ = std::fs::remove_file(&out_gz);
    assert_eq!(back.len(), 1);
    assert_eq!(back[0].span, (1, 100));
    assert_eq!(back[0].introns, vec![(31, 59)]);
}

#[test]
fn test_haar_half_widths_and_masking() {
    assert_eq!(SITE_HALF_WIDTHS, &[1, 2, 4, 8, 16, 32]);
    assert_eq!(PAIR_HALF_WIDTHS, &[4096, 8192]);
    assert_eq!(SITE_FEAT_DIM, 144);
    assert_eq!(PAIR_SITE_DIM, 24);
    assert_eq!(PAIR_FEAT_DIM, 48);

    let all_n = vec![4u8; 100];
    let idx_n = HaarIndex::new(&all_n);
    let mut feat = [1.0f64; SITE_FEAT_DIM];
    idx_n.eval_site_features(&all_n, 50, &mut feat);
    assert!(feat.iter().all(|&v| v == 0.0));
    let pfeat = idx_n.eval_pair_site(&all_n, 50);
    assert!(pfeat.iter().all(|&v| v == 0.0));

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
    HaarIndex::new(&seq_gt).eval_site_features(&seq_gt, 20, &mut fg);
    HaarIndex::new(&seq_ag).eval_site_features(&seq_ag, 20, &mut fa);
    for (a, b) in fg.iter().zip(&fa) {
        assert!((a - b).abs() < 1e-10);
    }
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
    let segments = [(codes.as_slice(), &idx, pos.as_slice(), 0usize)];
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

#[test]
fn test_splice_intron_study_and_self() {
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

    let self_pred = predict_self(&txs, &tx_seqs);
    assert_eq!(self_pred.len(), 20);
    assert_eq!(self_pred[0].introns, txs[0].introns);
}
