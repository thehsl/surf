use std::collections::HashSet;
use std::path::PathBuf;

use surfboard::annotate::build_output_records;
use surfboard::chains::{correct_transcripts, predict_alternative_splicing, valid_orf};
use surfboard::gff3::{Transcript, merge, parse_attributes, parse_gff3, write_gff3};
use surfboard::haar::{
    HAAR_HALF_WIDTHS, HaarComponent, HaarKernels, HaarMode, MAPPINGS, build_haar_dwt_approx,
    build_haar_dwt_detail, haar_dwt_scalogram,
};
use surfboard::logreg::{SiteFeatures, compute_mean_inv_std, fit_and_decision_function};
use surfboard::seq::{
    LUT, TextWriter, build_tx_seqs, is_stop_codon, read_fasta, revcomp, to_genomic_interval,
    to_tx_interval,
};
use surfboard::sites::{
    CandidateSite, Role, ValidPairs, build_candidates, extract_seed_info, scan_motif_in_spans,
};

fn temp_path(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("surfboard_test_{}_{}", std::process::id(), name));
    p
}

#[test]
fn test_seq_basics_and_intervals() {
    let seq: Vec<u8> = b"ACGTNacgt".iter().map(|&b| LUT[b as usize]).collect();
    assert_eq!(seq, vec![0, 1, 2, 3, 4, 0, 1, 2, 3]);
    assert_eq!(revcomp(&[0, 1, 2, 3, 4]), vec![4, 0, 1, 2, 3]);

    assert!(is_stop_codon(3, 0, 0));
    assert!(is_stop_codon(3, 0, 2));
    assert!(is_stop_codon(3, 2, 0));
    assert!(!is_stop_codon(0, 3, 2));

    let glen = 1000;
    for strand in [0u8, 1u8] {
        let (ts, te) = to_tx_interval(120, 45, strand, glen);
        let (gs, ge) = to_genomic_interval(ts, te, strand, glen);
        assert_eq!((gs, ge), (120, 164));
    }
}

#[test]
fn test_fasta_and_gzip_roundtrip() {
    let gz_path = temp_path("sample.fa.gz");
    {
        let mut tw = TextWriter::create(&gz_path).unwrap();
        writeln!(tw.writer(), ">chr2 second").unwrap();
        writeln!(tw.writer(), "ACGT ACGT").unwrap();
        writeln!(tw.writer(), ">chr1 first").unwrap();
        writeln!(tw.writer(), "ttaaNN").unwrap();
        tw.finish().unwrap();
    }
    let genome = read_fasta(&gz_path).unwrap();
    let _ = std::fs::remove_file(&gz_path);

    assert_eq!(genome.order, vec!["chr2".to_owned(), "chr1".to_owned()]);
    assert_eq!(genome.seqs["chr2"], vec![0, 1, 2, 3, 0, 1, 2, 3]);
    assert_eq!(genome.seqs["chr1"], vec![3, 3, 0, 0, 4, 4]);
}

#[test]
fn test_gff3_parse_merge_and_attributes() {
    assert_eq!(
        merge(&[(10, 20), (1, 5), (6, 9), (25, 30)]),
        vec![(1, 20), (25, 30)]
    );

    let attrs = parse_attributes("123ID=tx%201;Parent=gene%3A1;Note=hello%2Bworld");
    assert_eq!(attrs.get("ID").map(String::as_str), Some("tx 1"));
    assert_eq!(attrs.get("Parent").map(String::as_str), Some("gene:1"));
    assert_eq!(attrs.get("Note").map(String::as_str), Some("hello+world"));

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
    assert_eq!(trs[0].tid, "t1");
    assert_eq!(trs[0].cds, vec![(1, 30), (60, 100)]);

    assert_eq!(trs[0].exon, vec![(1, 30), (60, 100)]);
}

#[test]
fn test_haar_kernel_and_features() {
    for &hw in HAAR_HALF_WIDTHS {
        let detail = build_haar_dwt_detail(hw);
        let approx = build_haar_dwt_approx(hw);
        let expected_len = 2 * (hw + (hw / 2).max(1) - 1) + 1;
        assert_eq!(detail.len(), expected_len);
        assert_eq!(approx.len(), expected_len);
        let norm_detail: f64 = detail.iter().map(|c| c.re * c.re + c.im * c.im).sum();
        let norm_approx: f64 = approx.iter().map(|c| c.re * c.re + c.im * c.im).sum();
        let dot_tree_a: f64 = detail
            .iter()
            .zip(approx.iter())
            .map(|(a, b)| a.re * b.re)
            .sum();
        let dot_tree_b: f64 = detail
            .iter()
            .zip(approx.iter())
            .map(|(a, b)| a.im * b.im)
            .sum();
        let sum_re: f64 = detail.iter().map(|c| c.re).sum();
        let sum_im: f64 = detail.iter().map(|c| c.im).sum();
        assert!((norm_detail - 1.0).abs() < 1e-12);
        assert!((norm_approx - 1.0).abs() < 1e-12);
        assert!(dot_tree_a.abs() < 1e-12);
        assert!(dot_tree_b.abs() < 1e-12);
        assert!(sum_re.abs() < 1e-12);
        assert!(sum_im.abs() < 1e-12);
    }

    let kernels = HaarKernels::defaults();
    assert_eq!(kernels.site_feat_dim, 144);
    let all_n = vec![4u8; 100];
    let mut feat = vec![1.0f32; kernels.site_feat_dim];
    kernels.eval_site_features(&all_n, 50, &mut feat);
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
    let mut feat_gt = vec![0.0f32; kernels.site_feat_dim];
    let mut feat_ag = vec![0.0f32; kernels.site_feat_dim];
    kernels.eval_site_features(&seq_gt, 20, &mut feat_gt);
    kernels.eval_site_features(&seq_ag, 20, &mut feat_ag);
    for (a, b) in feat_gt.iter().zip(feat_ag.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    let codes: Vec<u8> = b"ACGTACGTACGTACGT"
        .iter()
        .map(|&b| LUT[b as usize])
        .collect();
    let sig: Vec<_> = codes.iter().map(|&c| MAPPINGS[c as usize][0]).collect();
    let sc_e = haar_dwt_scalogram(&sig, &[1, 2, 4], HaarComponent::Detail, HaarMode::Energy);
    let sc_p = haar_dwt_scalogram(&sig, &[1, 2, 4], HaarComponent::Approx, HaarMode::Phase);
    assert_eq!(sc_e.len(), codes.len() * 3);
    assert_eq!(sc_p.len(), codes.len() * 3);
    assert!(sc_e.iter().all(|v| v.is_finite() && *v >= 0.0));
}

#[test]
fn test_logreg_onthefly_optimality() {
    let mut dna = Vec::new();
    for i in 0..400 {
        if i % 4 == 0 {
            dna.extend_from_slice(b"ATGATGATGATGATGATGATGATGATGATG");
        } else {
            dna.extend_from_slice(b"CCCCCCCCCCGTCCCCCCCCCCAGCCCCCC");
        }
    }
    let codes: Vec<u8> = dna.iter().map(|&b| LUT[b as usize]).collect();
    let spans = vec![(1i64, codes.len() as i64)];
    let pos = scan_motif_in_spans(&codes, &spans, LUT[b'G' as usize], LUT[b'T' as usize]);
    assert!(pos.len() >= 20);

    let kernels = HaarKernels::defaults();
    let d = kernels.site_feat_dim;
    let y: Vec<bool> = (0..pos.len()).map(|i| i % 5 == 0).collect();
    let n_pos = y.iter().filter(|&&b| b).count();
    let n_neg = y.len() - n_pos;

    let segments = [(codes.as_slice(), pos.as_slice(), 0usize)];
    let mat = SiteFeatures {
        segments: &segments,
        kernels: &kernels,
        n_samples: pos.len(),
        d,
    };

    let (mu, inv_sd) = compute_mean_inv_std(&mat);
    let post = fit_and_decision_function(&mat, &mu, &inv_sd, &y, n_pos, n_neg);
    assert_eq!(post.len(), pos.len());

    let sum_resid: f64 = post
        .iter()
        .zip(y.iter())
        .map(|(&eta, &yi)| {
            let p = 1.0 / (1.0 + (-eta).exp());
            p - if yi { 1.0 } else { 0.0 }
        })
        .sum();
    assert!(sum_resid.abs() < 1e-4, "sum_resid={sum_resid}");
}

#[test]
fn test_valid_orf_spliced() {
    let tx: Vec<u8> = b"ATGGCATAA".iter().map(|&b| LUT[b as usize]).collect();
    assert!(valid_orf(&[(1, 4), (5, 9)], &tx));

    let tx_bad: Vec<u8> = b"ATGTAAGCA".iter().map(|&b| LUT[b as usize]).collect();
    assert!(!valid_orf(&[(1, 4), (5, 9)], &tx_bad));

    assert!(!valid_orf(&[(1, 8)], &tx));
}

#[test]
fn test_annotate_cds_phases_minus_strand_and_dedup() {
    let mut tr1 = Transcript::new("chr1".into(), "-".into(), "g1".into(), "t1".into());
    tr1.cds = vec![(10, 20), (30, 39)];
    tr1.exon = tr1.cds.clone();

    let mut tr2 = tr1.clone();
    tr2.tid = "t2".into();

    let records = build_output_records(&[tr1, tr2]);

    assert_eq!(records.len(), 6);
    let cds_recs: Vec<_> = records.iter().filter(|r| r.feature == "CDS").collect();
    assert_eq!(cds_recs.len(), 2);

    assert_eq!(cds_recs[0].start, 10);
    assert_eq!(cds_recs[0].phase, "2");
    assert_eq!(cds_recs[1].start, 30);
    assert_eq!(cds_recs[1].phase, "0");

    let out_gz = temp_path("out.gff3.gz");
    write_gff3(&out_gz, &records, &[("chr1".to_owned(), 100)]).unwrap();
    let parsed_back = parse_gff3(&out_gz).unwrap();
    let _ = std::fs::remove_file(&out_gz);
    assert_eq!(parsed_back.len(), 1);
    assert_eq!(parsed_back[0].cds, vec![(10, 20), (30, 39)]);
}

#[test]
fn test_end_to_end_pipeline_empty_sites() {
    let fa = temp_path("e2e.fa");
    std::fs::write(&fa, ">chr1\nATGGCCGCCGCCTAA\n").unwrap();
    let genome = read_fasta(&fa).unwrap();
    let _ = std::fs::remove_file(&fa);

    let mut tr = Transcript::new("chr1".into(), "+".into(), "g1".into(), "t1".into());
    tr.cds = vec![(1, 15)];
    tr.exon = vec![(1, 15)];
    let trs = vec![tr];

    let tx_seqs = build_tx_seqs(&genome);
    let (seed_sites, valid_pairs, merged) = extract_seed_info(&trs, &tx_seqs);
    assert!(seed_sites.is_empty());
    assert_eq!(valid_pairs, HashSet::new());
    let cands = build_candidates(&genome, &tx_seqs, &seed_sites, &merged);
    assert!(cands.is_empty());
    let corrected = correct_transcripts(&trs, &cands, &valid_pairs, &tx_seqs);
    assert_eq!(corrected.len(), 1);
}

#[test]
fn test_predict_alternative_splicing_all_events() {
    let seq_str = concat!(
        "ATGGCC",
        "GTAACAGGCCGTAAGCCAG",
        "GCCGCC",
        "GTCCAG",
        "GCCTAA"
    );
    let fa = temp_path("as_test.fa");
    std::fs::write(&fa, format!(">chr1\n{seq_str}\n")).unwrap();
    let genome = read_fasta(&fa).unwrap();
    let _ = std::fs::remove_file(&fa);
    let tx_seqs = build_tx_seqs(&genome);

    let mut tr = Transcript::new("chr1".into(), "+".into(), "g1".into(), "t1".into());
    tr.cds = vec![(1, 6), (26, 31), (38, 43)];
    tr.exon = tr.cds.clone();

    let mut valid_pairs: ValidPairs = HashSet::new();
    valid_pairs.insert((*b"GT", *b"AG"));

    let mk = |tx_start: i64, role: Role, score: f64, post: f64, is_seed: bool| CandidateSite {
        seqid: "chr1".into(),
        strand: 0,
        tx_start,
        role,
        motif: if role == Role::Donor { *b"GT" } else { *b"AG" },
        score,
        post,
        is_seed,
    };

    let mut cands = vec![
        mk(7, Role::Donor, 4.0, 1.5, true),
        mk(12, Role::Acceptor, 2.0, 2.0, false),
        mk(17, Role::Donor, 2.0, 2.0, false),
        mk(24, Role::Acceptor, 1.0, -0.5, true),
        mk(32, Role::Donor, 1.0, -0.5, true),
        mk(36, Role::Acceptor, 4.0, 1.5, true),
    ];
    cands.sort_by(|a, b| {
        a.tx_start
            .cmp(&b.tx_start)
            .then_with(|| a.role.cmp(&b.role))
    });

    let res = predict_alternative_splicing(&[tr.clone()], &cands, &valid_pairs, &tx_seqs, 0.0);
    let chains: HashSet<Vec<(i64, i64)>> = res.iter().map(|t| t.cds.clone()).collect();

    assert!(chains.contains(&vec![(1, 6), (26, 31), (38, 43)]));
    assert!(chains.contains(&vec![(1, 6), (14, 16), (26, 31), (38, 43)]));
    assert!(chains.contains(&vec![(1, 6), (38, 43)]));
    assert!(chains.contains(&vec![(1, 6), (14, 31), (38, 43)]));

    let mut cands_ir = cands.clone();
    cands_ir[5].post = -0.5;
    let res_ir =
        predict_alternative_splicing(&[tr.clone()], &cands_ir, &valid_pairs, &tx_seqs, 0.0);
    let chains_ir: HashSet<Vec<(i64, i64)>> = res_ir.iter().map(|t| t.cds.clone()).collect();
    assert!(chains_ir.contains(&vec![(1, 6), (26, 43)]));

    let high_thr = predict_alternative_splicing(&[tr], &cands, &valid_pairs, &tx_seqs, 2.5);
    assert_eq!(high_thr.len(), 1);
}
