use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use surfboard::annotate::build_output_records;
use surfboard::chains::{PairingModel, resolve_transcripts, valid_orf};
use surfboard::gff3::{Transcript, merge, parse_attributes, parse_gff3, write_gff3};
use surfboard::haar::{
    HAAR_HALF_WIDTHS, HaarIndex, MAPPINGS, PAIRING_HAAR_HALF_WIDTH, SITE_FEAT_DIM,
    build_haar_dwt_approx, build_haar_dwt_detail,
};
use surfboard::logreg::{SiteFeatures, fit_dense_logreg, fit_logreg};
use surfboard::seq::{
    LUT, TextWriter, build_tx_seqs, is_stop_codon, read_fasta, revcomp, to_genomic_interval,
    to_tx_interval,
};
use surfboard::sites::{
    CandidateSite, Role, ValidPairs, build_candidates, extract_seed_info, scan_motif_in_spans,
};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("surfboard_test_{}_{}", std::process::id(), name))
}

#[test]
fn test_seq_basics_and_intervals() {
    let seq: Vec<u8> = b"ACGTNacgt".iter().map(|&b| LUT[b as usize]).collect();
    assert_eq!(seq, vec![0, 1, 2, 3, 4, 0, 1, 2, 3]);
    assert_eq!(revcomp(&[0, 1, 2, 3, 4]), vec![4, 0, 1, 2, 3]);
    assert!(is_stop_codon(3, 0, 0) && is_stop_codon(3, 0, 2) && is_stop_codon(3, 2, 0));
    assert!(!is_stop_codon(0, 3, 2));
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
        let norm_d: f64 = detail.iter().map(|c| c.norm_sq()).sum();
        let norm_a: f64 = approx.iter().map(|c| c.norm_sq()).sum();
        assert!((norm_d - 1.0).abs() < 1e-12 && (norm_a - 1.0).abs() < 1e-12);
    }

    assert_eq!(SITE_FEAT_DIM, 144);
    let all_n = vec![4u8; 100];
    let idx_n = HaarIndex::new(&all_n);
    let mut feat = vec![1.0f64; SITE_FEAT_DIM];
    idx_n.eval_site_features(&all_n, 50, &mut feat);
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
    let (mut fg, mut fa) = (vec![0.0; SITE_FEAT_DIM], vec![0.0; SITE_FEAT_DIM]);
    HaarIndex::new(&seq_gt).eval_site_features(&seq_gt, 20, &mut fg);
    HaarIndex::new(&seq_ag).eval_site_features(&seq_ag, 20, &mut fa);
    for (a, b) in fg.iter().zip(&fa) {
        assert!((a - b).abs() < 1e-10);
    }
}

#[test]
fn test_logreg_onthefly_optimality() {
    let mut dna = Vec::new();
    for i in 0..400 {
        dna.extend_from_slice(if i % 4 == 0 {
            b"ATGATGATGATGATGATGATGATGATGATG"
        } else {
            b"CCCCCCCCCCGTCCCCCCCCCCAGCCCCCC"
        });
    }
    let codes: Vec<u8> = dna.iter().map(|&b| LUT[b as usize]).collect();
    let pos = scan_motif_in_spans(
        &codes,
        &[(1, codes.len() as i64)],
        LUT[b'G' as usize],
        LUT[b'T' as usize],
    );
    let y: Vec<bool> = (0..pos.len()).map(|i| i % 5 == 0).collect();
    let idx = HaarIndex::new(&codes);
    let segments = [(codes.as_slice(), &idx, pos.as_slice(), 0usize)];
    let mat = SiteFeatures {
        segments: &segments,
        n_samples: pos.len(),
    };
    let (_, post) = fit_logreg(&mat, &y, 1.0).unwrap();
    let sum_resid: f64 = post
        .iter()
        .zip(&y)
        .map(|(&eta, &yi)| 1.0 / (1.0 + (-eta).exp()) - if yi { 1.0 } else { 0.0 })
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
    assert_eq!(cds_recs[0].phase, "2");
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
    let cands = build_candidates(&genome, &tx_seqs, &seed_sites, &merged);
    assert!(cands.is_empty());
    let corrected = resolve_transcripts(&trs, &cands, &valid_pairs, &tx_seqs, false, 0.0);
    assert_eq!(corrected.len(), 1);
}

#[test]
fn test_resolve_transcripts_polishing_and_as_events() {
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

    let mk = |tx_start: i64, role: Role, score: f64, is_seed: bool| CandidateSite {
        seqid: "chr1".into(),
        strand: 0,
        tx_start,
        role,
        motif: if role == Role::Donor { *b"GT" } else { *b"AG" },
        score,
        post: score,
        is_seed,
    };

    let cands_polish = vec![
        mk(7, Role::Donor, 4.0, true),
        mk(12, Role::Acceptor, 2.0, false),
        mk(24, Role::Acceptor, -1.0, true),
        mk(32, Role::Donor, 3.0, true),
        mk(36, Role::Acceptor, 4.0, true),
    ];
    let polished = resolve_transcripts(
        &[tr.clone()],
        &cands_polish,
        &valid_pairs,
        &tx_seqs,
        false,
        0.0,
    );
    assert_eq!(polished[0].cds, vec![(1, 6), (14, 31), (38, 43)]);

    let cands = vec![
        mk(7, Role::Donor, 4.0, true),
        mk(12, Role::Acceptor, 2.0, false),
        mk(17, Role::Donor, 2.0, false),
        mk(24, Role::Acceptor, 3.5, true),
        mk(32, Role::Donor, 3.5, true),
        mk(36, Role::Acceptor, 4.0, true),
    ];
    let res = resolve_transcripts(&[tr.clone()], &cands, &valid_pairs, &tx_seqs, true, 0.0);
    let chains: HashSet<Vec<_>> = res.iter().map(|t| t.cds.clone()).collect();
    assert!(chains.contains(&vec![(1, 6), (14, 16), (26, 31), (38, 43)]));
    assert!(chains.contains(&vec![(1, 6), (26, 31), (38, 43)]));
    assert!(chains.contains(&vec![(1, 6), (14, 31), (38, 43)]));

    let cands_skip = vec![
        mk(7, Role::Donor, 4.0, true),
        mk(24, Role::Acceptor, -0.2, true),
        mk(32, Role::Donor, -0.2, true),
        mk(36, Role::Acceptor, 4.0, true),
    ];
    let res_skip = resolve_transcripts(
        &[tr.clone()],
        &cands_skip,
        &valid_pairs,
        &tx_seqs,
        true,
        -0.5,
    );
    let chains_skip: HashSet<Vec<_>> = res_skip.iter().map(|t| t.cds.clone()).collect();
    assert!(chains_skip.contains(&vec![(1, 6), (38, 43)]));
    assert!(chains_skip.contains(&vec![(1, 6), (26, 31), (38, 43)]));

    let cands_ir = vec![
        mk(7, Role::Donor, 4.0, true),
        mk(24, Role::Acceptor, 3.0, true),
        mk(32, Role::Donor, 0.2, true),
        mk(36, Role::Acceptor, 0.2, true),
    ];
    let res_ir = resolve_transcripts(&[tr.clone()], &cands_ir, &valid_pairs, &tx_seqs, true, -0.5);
    let chains_ir: HashSet<Vec<_>> = res_ir.iter().map(|t| t.cds.clone()).collect();
    assert!(chains_ir.contains(&vec![(1, 6), (26, 43)]));

    let high_thr = resolve_transcripts(&[tr], &cands_polish, &valid_pairs, &tx_seqs, true, 5.0);
    assert_eq!(high_thr.len(), 1);
}

#[test]
fn test_split_stop_codon_blocked_across_splice_junction() {
    let seq_str = concat!("ATGT", "GTAAGTCCAG", "AAGCCTAA", "GCCGCC");
    let fa = temp_path("split_stop.fa");
    std::fs::write(&fa, format!(">chr1\n{seq_str}\n")).unwrap();
    let genome = read_fasta(&fa).unwrap();
    let _ = std::fs::remove_file(&fa);
    let tx_seqs = build_tx_seqs(&genome);

    let mut tr = Transcript::new("chr1".into(), "+".into(), "g1".into(), "t1".into());
    tr.cds = vec![(1, 4), (15, 22)];
    tr.exon = tr.cds.clone();

    let mut valid_pairs: ValidPairs = HashSet::new();
    valid_pairs.insert((*b"GT", *b"AG"));
    let cands = vec![
        CandidateSite {
            seqid: "chr1".into(),
            strand: 0,
            tx_start: 5,
            role: Role::Donor,
            motif: *b"GT",
            score: 3.0,
            post: 3.0,
            is_seed: true,
        },
        CandidateSite {
            seqid: "chr1".into(),
            strand: 0,
            tx_start: 13,
            role: Role::Acceptor,
            motif: *b"AG",
            score: 3.0,
            post: 3.0,
            is_seed: true,
        },
    ];
    let res = resolve_transcripts(&[tr], &cands, &valid_pairs, &tx_seqs, false, 0.0);
    assert_eq!(res.len(), 1);
    assert!(!valid_orf(&res[0].cds, tx_seqs.get("chr1", 0)));
}

#[test]
fn test_haar_index_and_pairing_model() {
    let seq: Vec<u8> = (0..200usize).map(|i| ((i * 7 + 3) % 5) as u8).collect();
    let hw = 8usize;
    let idx = HaarIndex::new(&seq);
    let (det_k, app_k) = (build_haar_dwt_detail(hw), build_haar_dwt_approx(hw));
    let r = (det_k.len() / 2) as i64;
    for &pos in &[1i64, 5, 42, 100, 198, 200] {
        let got = idx.eval_12(&seq, pos, hw);
        let c = pos - 1;
        for (ki, kernel) in [&det_k, &app_k].iter().enumerate() {
            for (mi, &m) in [0usize, 2, 4].iter().enumerate() {
                let (mut re, mut im) = (0.0, 0.0);
                for (tap, kv) in kernel.iter().enumerate() {
                    let p = c + (tap as i64 - r);
                    if p >= 0 && (p as usize) < seq.len() {
                        let z = MAPPINGS[seq[p as usize] as usize][m];
                        re += z.re * kv.re - z.im * kv.im;
                        im += z.re * kv.im + z.im * kv.re;
                    }
                }
                assert!((got[ki * 6 + mi] - re).abs() < 1e-10);
                assert!((got[ki * 6 + 3 + mi] - im).abs() < 1e-10);
            }
        }
    }

    let x = vec![
        -2.0, -1.5, -1.8, -1.2, -1.4, -1.1, -1.6, -1.3, 1.5, 1.8, 2.0, 1.7, 1.2, 1.6, 1.9, 1.4,
    ];
    let y = vec![false, false, false, false, true, true, true, true];
    let clf = fit_dense_logreg(&x, &y, 8, 2, 1.0).unwrap();
    assert!(clf.score(&[2.0, 2.0]) > clf.score(&[-2.0, -2.0]));

    let mut state = 123456789u64;
    let dna: Vec<u8> = (0..40_000)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            b"ACGT"[((state >> 32) & 3) as usize]
        })
        .collect();
    let fa = temp_path("pair_model.fa");
    std::fs::write(
        &fa,
        format!(">chr1\n{}\n", std::str::from_utf8(&dna).unwrap()),
    )
    .unwrap();
    let genome = read_fasta(&fa).unwrap();
    let _ = std::fs::remove_file(&fa);
    let tx_seqs = build_tx_seqs(&genome);

    let trs: Vec<Transcript> = (0..8i64)
        .map(|g| {
            let o = 1000 + g * 4500;
            let mut tr =
                Transcript::new("chr1".into(), "+".into(), format!("g{g}"), format!("t{g}"));
            tr.cds = vec![
                (o, o + 150),
                (o + 450, o + 600),
                (o + 2600, o + 2750),
                (o + 3050, o + 3200),
            ];
            tr.exon = tr.cds.clone();
            tr
        })
        .collect();

    let tx = tx_seqs.get("chr1", 0);
    let mut map = HashMap::new();
    map.insert(("chr1", 0u8), HaarIndex::new(tx));
    let pm = PairingModel::fit(&trs, &map, &tx_seqs).unwrap();
    let wi = &map[&("chr1", 0u8)];
    let _ = PAIRING_HAAR_HALF_WIDTH;
    assert!(pm.score_pair(wi, tx, 1151, 1448) > pm.score_pair(wi, tx, 1151, 3598));
}
