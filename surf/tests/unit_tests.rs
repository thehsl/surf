use std::f64::consts::FRAC_1_SQRT_2;
use std::io::Cursor;
use std::path::PathBuf;

use surf::eval::evaluate_splicing;
use surf::gff3::{Transcript, merge, parse_attributes, parse_gff3_dataset_from, parse_gff3_from};
use surf::haar::{HaarIndex, ORTHO_HAAR_OPS, SITE_FEAT_DIM};
use surf::io::{
    TextReader, TextWriter, compute_cds_phases, write_bed, write_bed_to, write_gff3_to,
};
use surf::mlp::{RowSource, fit_mlp};
use surf::seq::{
    Genome, Motif2, Strand, StrandSeqs, base_code, orient_interval, read_fasta, read_fasta_from,
    revcomp,
};
use surf::splice::{
    IndexedGenome, MotifPairFilter, assign_locus_folds, predict_self, predict_transcripts,
    refine_dataset, run_study, select_canonical_transcripts,
};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("surf_test_{}_{}", std::process::id(), name))
}

#[test]
fn test_seq_strand_motif_and_intervals() {
    let seq: Vec<u8> = b"ACGTNacgt".iter().map(|&b| base_code(b)).collect();
    assert_eq!(seq, vec![0, 1, 2, 3, 4, 0, 1, 2, 3]);
    assert_eq!(revcomp(&[0, 1, 2, 3, 4]), vec![4, 0, 1, 2, 3]);
    assert_eq!(Strand::parse("+"), Some(Strand::Plus));
    assert_eq!(Strand::parse("-"), Some(Strand::Minus));
    assert_eq!(Strand::parse("."), None);
    assert_eq!(Motif2::at(&seq, 1).map(Motif2::index), Some(1));
    assert_eq!(Motif2::at(&seq, 4), None);

    for strand in [Strand::Plus, Strand::Minus] {
        let (ts, te) = orient_interval(120, 164, strand, 1000);
        assert_eq!(orient_interval(ts, te, strand, 1000), (120, 164));
    }
}

#[test]
fn test_fasta_stream_and_gzip_roundtrip() {
    let mut mem = Cursor::new(&b">s1\nACGT\n"[..]);
    let g_mem = read_fasta_from(&mut mem, "mem").unwrap();
    assert_eq!(g_mem["s1"].len(), 4);

    let gz_path = temp_path("sample.fa.gz");
    {
        let mut tw = TextWriter::create(&gz_path).unwrap();
        writeln!(tw.writer(), ">chr2 second\nACGT ACGT\n>chr1 first\nttaaNN").unwrap();
        tw.finish().unwrap();
    }
    let genome = read_fasta(&gz_path).unwrap();
    let _ = std::fs::remove_file(&gz_path);
    assert_eq!(genome["chr2"], vec![0, 1, 2, 3, 0, 1, 2, 3]);
    assert_eq!(genome["chr1"], vec![3, 3, 0, 0, 4, 4]);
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
    let expected = "chr1\t30\t59\tg1.intron1\nchr1\t100\t119\tg1.intron2\n";
    assert_eq!(String::from_utf8(buf).unwrap(), expected);

    let out_gz = temp_path("roundtrip.surf.bed.gz");
    write_bed(&out_gz, &trs).unwrap();
    let mut reader = TextReader::open(&out_gz).unwrap();
    let (mut back, mut line) = (String::new(), String::new());
    while reader.reader().read_line(&mut line).unwrap() > 0 {
        back.push_str(&line);
        line.clear();
    }
    reader.finish().unwrap();
    let _ = std::fs::remove_file(&out_gz);
    assert_eq!(back, expected);

    let raw_ncrna = "##gff-version 3\n\
        chr1\tsrc\tgene\t1\t300\t.\t+\t.\tID=g_nc\n\
        chr1\tsrc\tlnc_RNA\t1\t300\t.\t+\t.\tID=nc1;Parent=g_nc\n\
        chr1\tsrc\texon\t1\t80\t.\t+\t.\tParent=nc1\n\
        chr1\tsrc\texon\t200\t300\t.\t+\t.\tParent=nc1\n\
        chr1\tsrc\tlnc_RNA\t1\t300\t.\t+\t.\tID=nc2;Parent=g_nc\n\
        chr1\tsrc\texon\t1\t100\t.\t+\t.\tParent=nc2\n\
        chr1\tsrc\texon\t200\t300\t.\t+\t.\tParent=nc2\n\
        chr1\tsrc\ttranscript\t400\t700\t.\t+\t.\tID=utr_tx;Parent=g_utr\n\
        chr1\tsrc\tCDS\t550\t700\t.\t+\t0\tParent=utr_tx\n\
        chr1\tsrc\tintron\t450\t520\t.\t+\t.\tParent=utr_tx\n";
    let nc_canon = select_canonical_transcripts(
        &parse_gff3_from(&mut Cursor::new(raw_ncrna.as_bytes()), "mem").unwrap(),
    );
    assert_eq!(nc_canon.len(), 2);
    let utr_tr = nc_canon.iter().find(|t| t.tid == "utr_tx").unwrap();
    assert!(utr_tr.span.0 < 450 && utr_tr.span.1 >= 700);
}

#[test]
fn test_haar_ortho_features_and_masking() {
    assert_eq!(SITE_FEAT_DIM, 48);

    let mut feat = [1.0f64; SITE_FEAT_DIM];
    HaarIndex::new(&[4u8; 100]).eval_site_features(50, &mut feat);
    assert!(feat.iter().all(|&v| v == 0.0));

    let mut seq_gt: Vec<u8> = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
        .iter()
        .map(|&b| base_code(b))
        .collect();
    let mut seq_ag = seq_gt.clone();
    (seq_gt[19], seq_gt[20]) = (base_code(b'G'), base_code(b'T'));
    (seq_ag[19], seq_ag[20]) = (base_code(b'A'), base_code(b'G'));
    let (mut fg, mut fa) = ([0.0; SITE_FEAT_DIM], [0.0; SITE_FEAT_DIM]);
    HaarIndex::new(&seq_gt).eval_site_features(20, &mut fg);
    HaarIndex::new(&seq_ag).eval_site_features(20, &mut fa);
    assert!(fg.iter().zip(&fa).all(|(a, b)| (a - b).abs() < 1e-10));

    let sample_seq: Vec<u8> = b"ATGGCCGAATTCCGTACGTAACGTNNTTGGCCAAGTACGTACGTACGTTTAGGCTAACCGGTT"
        .iter()
        .map(|&b| base_code(b))
        .collect();
    let sample_idx = HaarIndex::new(&sample_seq);
    for tx_pos in [1i64, 5, 25, sample_seq.len() as i64 - 1] {
        let mut got = [0.0f64; SITE_FEAT_DIM];
        sample_idx.eval_site_features(tx_pos, &mut got);
        let p0 = tx_pos - 1;
        let mut expected = [0.0f64; SITE_FEAT_DIM];
        for (wi, &(a0, a1, b0, b1, sign)) in ORTHO_HAAR_OPS.iter().enumerate() {
            let norm = 1.0 / ((a1 - a0 + b1 - b0) as f64).sqrt();
            let mut w = [0.0f64; 4];
            for (lo, hi, s) in [(a0, a1, 1.0), (b0, b1, sign)] {
                for off in lo..hi {
                    let pos = if off < 0 { p0 + off } else { p0 + 2 + off };
                    if pos >= 0 && pos < sample_seq.len() as i64 {
                        let c = sample_seq[pos as usize];
                        if c < 4 {
                            w[c as usize] += s;
                        }
                    }
                }
            }
            let base = wi * 3;
            expected[base] = (w[0] - w[3]) * FRAC_1_SQRT_2 * norm;
            expected[base + 1] = (w[1] - w[2]) * FRAC_1_SQRT_2 * norm;
            expected[base + 2] = (w[0] - w[1] - w[2] + w[3]) * 0.5 * norm;
        }
        assert!(
            got.iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-12)
        );
    }
}

#[test]
fn test_splice_study_and_motif_filter() {
    let mut seq = Vec::new();
    let mut txs = Vec::new();
    let exon_body = b"GCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCC";
    let intron_body = b"ATATATATATATATATATATATGTATATATATATATATATAGATATATATATATATATAT";
    let flank_a = vec![b'A'; 100];

    for g in 0..20 {
        let start = seq.len() as i64 + 1;
        seq.extend_from_slice(&flank_a);
        seq.extend_from_slice(exon_body);
        seq.extend_from_slice(b"CAG");
        let i1_start = seq.len() as i64 + 1;
        seq.extend_from_slice(b"GTAAGT");
        seq.extend_from_slice(intron_body);
        seq.extend_from_slice(b"TTTTTTTCAG");
        let i1_end = seq.len() as i64;
        seq.extend_from_slice(exon_body);
        seq.extend_from_slice(&flank_a);
        let end = seq.len() as i64;
        seq.extend_from_slice(b"GGGGGGGGGGGGGGGGGGGG");

        txs.push(Transcript {
            seqid: "chr1".into(),
            strand: "+".into(),
            gid: format!("g{g}"),
            tid: format!("t{g}"),
            span: (start, end),
            introns: vec![(i1_start, i1_end)],
        });
    }

    let mut genome = Genome::new();
    genome.insert("chr1".into(), seq.iter().map(|&b| base_code(b)).collect());
    let tx_seqs = StrandSeqs::new(&genome);
    let canon = select_canonical_transcripts(&txs);
    assert_eq!(canon.len(), 20);
    assert_eq!(assign_locus_folds(&canon, 5).len(), 20);

    let rep = run_study(&txs, &tx_seqs);
    assert_eq!(rep.n_genes, 20);
    assert!(rep.intron.f1() >= 0.9, "intron F1 = {}", rep.intron.f1());
    assert!(rep.chain.f1() >= 0.9, "chain F1 = {}", rep.chain.f1());
    assert!(rep.to_string().contains("genes: 20"));

    let self_pred = predict_self(&txs, &tx_seqs);
    assert_eq!(self_pred.len(), 20);
    assert_eq!(self_pred[0].introns, txs[0].introns);

    let indexed = IndexedGenome::build(&txs[..1], &tx_seqs);
    let custom = predict_transcripts(|_, _| vec![(10, 25), (10, 40)], &txs[..1], &indexed);
    assert_eq!(custom[0].introns, vec![(10, 25), (10, 40)]);
    assert_eq!(evaluate_splicing(&custom, &custom).intron.f1(), 1.0);
    let mut multi_buf = Vec::new();
    write_bed_to(&mut multi_buf, &custom, "mem").unwrap();
    assert_eq!(String::from_utf8(multi_buf).unwrap().lines().count(), 2);

    let mpm = MotifPairFilter::gt_ag();
    assert!(mpm.contains(
        Motif2::from_codes(base_code(b'G'), base_code(b'T')).unwrap(),
        Motif2::from_codes(base_code(b'A'), base_code(b'G')).unwrap(),
    ));
    assert!(!mpm.contains(
        Motif2::from_codes(base_code(b'G'), base_code(b'C')).unwrap(),
        Motif2::from_codes(base_code(b'A'), base_code(b'G')).unwrap(),
    ));
    assert!(!mpm.contains(
        Motif2::from_codes(base_code(b'A'), base_code(b'T')).unwrap(),
        Motif2::from_codes(base_code(b'A'), base_code(b'C')).unwrap(),
    ));
    assert!(!mpm.contains(
        Motif2::from_codes(base_code(b'C'), base_code(b'C')).unwrap(),
        Motif2::from_codes(base_code(b'T'), base_code(b'T')).unwrap(),
    ));
}

struct DenseRows<'a>(&'a [[f64; 4]]);

impl RowSource for DenseRows<'_> {
    fn nrows(&self) -> usize {
        self.0.len()
    }
    fn ncols(&self) -> usize {
        4
    }
    fn for_each_row<F: FnMut(usize, &[f64])>(&self, start: usize, end: usize, mut f: F) {
        for (i, r) in self.0[start..end].iter().enumerate() {
            f(start + i, r);
        }
    }
}

#[test]
fn test_mlp_nonlinear() {
    let mut rows = Vec::with_capacity(400);
    let mut y = Vec::with_capacity(400);
    for i in 0..400 {
        let a = if i % 4 < 2 { 1.0 } else { -1.0 };
        let b = if i % 2 == 0 { 1.0 } else { -1.0 };
        let jitter = ((i % 7) as f64 - 3.0) * 0.03;
        rows.push([a + jitter, -a, b - jitter, -b]);
        y.push((a * b) > 0.0);
    }
    let mdl = fit_mlp(&DenseRows(&rows), &y, 1e-3, 40, 7).unwrap();
    let correct = rows
        .iter()
        .zip(&y)
        .filter(|(r, lab)| (mdl.score(*r) > 0.0) == **lab)
        .count();
    assert!(correct >= 390, "mlp xor correct = {correct}/400");
}

#[test]
fn test_gff3_dataset_phase_utr_and_passthrough() {
    let raw = "##gff-version 3\n\
        c1\tsrc\tgene\t1\t200\t.\t+\t.\tID=g1\n\
        c1\tsrc\tmRNA\t1\t200\t.\t+\t.\tID=t1;Parent=g1\n\
        c1\tsrc\texon\t1\t20\t.\t+\t.\tParent=t1\n\
        c1\tsrc\tfive_prime_UTR\t1\t20\t.\t+\t.\tParent=t1\n\
        c1\tsrc\texon\t40\t100\t.\t+\t.\tParent=t1\n\
        c1\tsrc\tfive_prime_UTR\t40\t50\t.\t+\t.\tParent=t1\n\
        c1\tsrc\tCDS\t51\t100\t.\t+\t0\tParent=t1\n\
        c1\tsrc\texon\t150\t200\t.\t+\t.\tParent=t1\n\
        c1\tsrc\tCDS\t150\t180\t.\t+\t1\tParent=t1\n\
        c1\tsrc\tthree_prime_UTR\t181\t200\t.\t+\t.\tParent=t1\n";
    let mut ds = parse_gff3_dataset_from(&mut Cursor::new(raw.as_bytes()), "mem").unwrap();
    assert_eq!(ds.txs.len(), 1);
    ds.txs[0].apply_cds(vec![(51, 97), (150, 180)]);
    assert_eq!(ds.txs[0].exons, vec![(1, 20), (40, 97), (150, 200)]);
    assert_eq!(
        compute_cds_phases(&[(51, 97), (150, 180)], Strand::Plus),
        vec![0, 1]
    );
    assert_eq!(
        compute_cds_phases(&[(51, 97), (150, 180)], Strand::Minus),
        vec![2, 0]
    );
    let mut buf = Vec::new();
    write_gff3_to(&mut buf, &ds, "mem").unwrap();
    let text = String::from_utf8(buf).unwrap();
    assert!(text.contains("five_prime_UTR\t1\t20"));
    assert!(text.contains("CDS\t150\t180\t.\t+\t1"));

    let mut genome = Genome::new();
    genome.insert("c1".into(), vec![0u8; 300]);
    let strand_seqs = StrandSeqs::new(&genome);
    ds.txs[0].modified = false;
    let stats = refine_dataset(&mut ds, &strand_seqs);
    assert!(stats.passed_through);
    assert_eq!(stats.repaired_tx, 0);
    assert_eq!(stats.pruned_tx, 0);
    assert!(!ds.txs[0].modified);
    assert!(!ds.txs[0].pruned);
    assert_eq!(ds.txs[0].cds, vec![(51, 97), (150, 180)]);
}

#[test]
fn test_refine_gt_ag_only_no_repair_and_non_atg_stop_passthrough() {
    let mut seq = Vec::new();
    let mut gff = String::from("##gff-version 3\n");
    let exon_pre = b"GCCGCCGCCGCCGCCGCCGCCGCCGCCGTGCCGGCCGCCGCCGCCGCCGCCGCCGCCGCC";
    let exon_post = b"GCCGCCGCCGCCGCCGCCGCCGCCGCCCAGGCCGCCGCCGCCGCCGCCGCCGCCGCC";
    let intron_body = b"ATATATATATATATATATATATGTATATATATATATATATAGATATATATATATATATAT";
    let flank = vec![b'A'; 80];

    for g in 0..120 {
        seq.extend_from_slice(&flank);
        let c1_start = seq.len() as i64 + 1;
        seq.extend_from_slice(if g < 5 { b"ATG" } else { b"CTG" });
        seq.extend_from_slice(exon_pre);
        seq.extend_from_slice(b"CAG");
        let c1_end = seq.len() as i64;
        seq.extend_from_slice(b"GTAAGT");
        seq.extend_from_slice(intron_body);
        seq.extend_from_slice(b"TTTTTTTCAG");
        let c2_start = seq.len() as i64 + 1;
        seq.extend_from_slice(exon_post);
        seq.extend_from_slice(if g < 5 { b"TAA" } else { b"CCC" });
        let c2_end = seq.len() as i64;
        seq.extend_from_slice(&flank);
        gff.push_str(&format!(
            "c1\tsrc\tgene\t{c1_start}\t{c2_end}\t.\t+\t.\tID=g{g}\n\
             c1\tsrc\tmRNA\t{c1_start}\t{c2_end}\t.\t+\t.\tID=t{g};Parent=g{g}\n\
             c1\tsrc\tCDS\t{c1_start}\t{c1_end}\t.\t+\t0\tParent=t{g}\n\
             c1\tsrc\tCDS\t{c2_start}\t{c2_end}\t.\t+\t0\tParent=t{g}\n"
        ));
    }

    let add_bad_tx = |seq: &mut Vec<u8>,
                      gff: &mut String,
                      name: &str,
                      start_codon: &[u8],
                      stop_codon: &[u8],
                      donor: &[u8],
                      acceptor: &[u8]| {
        seq.extend_from_slice(&flank);
        let c1_start = seq.len() as i64 + 1;
        seq.extend_from_slice(start_codon);
        seq.extend_from_slice(intron_body);
        let c1_end = seq.len() as i64;
        seq.extend_from_slice(donor);
        seq.extend_from_slice(exon_pre);
        seq.extend_from_slice(acceptor);
        let c2_start = seq.len() as i64 + 1;
        seq.extend_from_slice(intron_body);
        seq.extend_from_slice(stop_codon);
        let c2_end = seq.len() as i64;
        seq.extend_from_slice(&flank);
        gff.push_str(&format!(
            "c1\tsrc\tgene\t{c1_start}\t{c2_end}\t.\t+\t.\tID=g_{name}\n\
             c1\tsrc\tmRNA\t{c1_start}\t{c2_end}\t.\t+\t.\tID=t_{name};Parent=g_{name}\n\
             c1\tsrc\tCDS\t{c1_start}\t{c1_end}\t.\t+\t0\tParent=t_{name}\n\
             c1\tsrc\tCDS\t{c2_start}\t{c2_end}\t.\t+\t0\tParent=t_{name}\n"
        ));
        ((c1_start, c1_end), (c2_start, c2_end))
    };

    let (gc_c1, gc_c2) = add_bad_tx(&mut seq, &mut gff, "gcag", b"ATG", b"TAA", b"GCAAGT", b"AG");
    let _ = add_bad_tx(
        &mut seq, &mut gff, "noatg", b"CTG", b"TAA", b"GCAAGT", b"AG",
    );
    let _ = add_bad_tx(
        &mut seq, &mut gff, "nostop", b"ATG", b"CCC", b"GCAAGT", b"AG",
    );

    seq.extend_from_slice(&flank);
    let sh_c1_start = seq.len() as i64 + 1;
    seq.extend_from_slice(b"ATG");
    seq.extend_from_slice(&exon_pre[..27]);
    let sh_c1_end = seq.len() as i64;
    seq.extend_from_slice(b"GTGCCGGCCGCCGCCGCCGCCGCCGCCGCCGCCCAG");
    let sh_true_d = seq.len() as i64 + 1;
    seq.extend_from_slice(b"GTAAGT");
    seq.extend_from_slice(intron_body);
    seq.extend_from_slice(b"TTTTTTTCAG");
    let sh_c2_start = seq.len() as i64 + 1;
    seq.extend_from_slice(exon_post);
    seq.extend_from_slice(b"TAA");
    let sh_c2_end = seq.len() as i64;
    seq.extend_from_slice(&flank);
    gff.push_str(&format!(
        "c1\tsrc\tgene\t{sh_c1_start}\t{sh_c2_end}\t.\t+\t.\tID=g_shift\n\
         c1\tsrc\tmRNA\t{sh_c1_start}\t{sh_c2_end}\t.\t+\t.\tID=t_shift;Parent=g_shift\n\
         c1\tsrc\tCDS\t{sh_c1_start}\t{sh_c1_end}\t.\t+\t0\tParent=t_shift\n\
         c1\tsrc\tCDS\t{sh_c2_start}\t{sh_c2_end}\t.\t+\t0\tParent=t_shift\n"
    ));

    seq.extend_from_slice(&flank);
    let del_c1_start = seq.len() as i64 + 1;
    seq.extend_from_slice(b"ATG");
    seq.extend_from_slice(b"ATATATATATATATATATATATAT");
    let del_c1_end = seq.len() as i64;
    seq.extend_from_slice(b"GTATATATATATATATATATATATATACAG");
    let del_c2_start = seq.len() as i64 + 1;
    seq.extend_from_slice(b"ATATATATATATATATATATATAT");
    seq.extend_from_slice(b"TAA");
    let del_c2_end = seq.len() as i64;
    seq.extend_from_slice(&flank);
    gff.push_str(&format!(
        "c1\tsrc\tmRNA\t{del_c1_start}\t{del_c2_end}\t.\t+\t.\tID=t_del;Parent=g0\n\
         c1\tsrc\tCDS\t{del_c1_start}\t{del_c1_end}\t.\t+\t0\tParent=t_del\n\
         c1\tsrc\tCDS\t{del_c2_start}\t{del_c2_end}\t.\t+\t0\tParent=t_del\n"
    ));

    seq.extend_from_slice(&flank);
    let ins_start = seq.len() as i64 + 1;
    seq.extend_from_slice(b"ATG");
    seq.extend_from_slice(exon_pre);
    seq.extend_from_slice(b"CAG");
    let ins_c1_end = seq.len() as i64;
    seq.extend_from_slice(b"GTAAGT");
    seq.extend_from_slice(intron_body);
    seq.extend_from_slice(b"ATTTTTTTTCAG");
    let ins_c2_start = seq.len() as i64 + 1;
    seq.extend_from_slice(exon_post);
    seq.extend_from_slice(b"TAA");
    let ins_end = seq.len() as i64;
    seq.extend_from_slice(&flank);
    gff.push_str(&format!(
        "c1\tsrc\tgene\t{ins_start}\t{ins_end}\t.\t+\t.\tID=g_ins\n\
         c1\tsrc\tmRNA\t{ins_start}\t{ins_end}\t.\t+\t.\tID=t_ins;Parent=g_ins\n\
         c1\tsrc\tCDS\t{ins_start}\t{ins_end}\t.\t+\t0\tParent=t_ins\n"
    ));

    let mut genome = Genome::new();
    genome.insert("c1".into(), seq.iter().map(|&b| base_code(b)).collect());
    let strand_seqs = StrandSeqs::new(&genome);
    let mut ds = parse_gff3_dataset_from(&mut Cursor::new(gff.as_bytes()), "mem").unwrap();
    let total_tx = ds.txs.len();
    let stats = refine_dataset(&mut ds, &strand_seqs);

    assert!(!stats.passed_through);
    assert_eq!(stats.pruned_tx, 0);
    assert_eq!(ds.txs.iter().filter(|t| !t.pruned).count(), total_tx);
    assert_eq!(
        stats.accepted_motifs,
        vec![(
            Motif2::from_codes(base_code(b'G'), base_code(b'T'))
                .unwrap()
                .index(),
            Motif2::from_codes(base_code(b'A'), base_code(b'G'))
                .unwrap()
                .index(),
        )]
    );
    assert!(stats.rejected_motifs.is_empty());

    let by_tid = |tid: &str| ds.txs.iter().find(|t| t.tid == tid).unwrap();
    assert!(!by_tid("t0").pruned);
    assert!(!by_tid("t0").modified);
    assert_eq!(by_tid("t_gcag").cds, vec![gc_c1, gc_c2]);
    assert!(!by_tid("t_gcag").modified);
    assert!(!by_tid("t_gcag").pruned);
    assert!(!by_tid("t_noatg").modified);
    assert!(!by_tid("t_noatg").pruned);
    assert!(!by_tid("t_nostop").modified);
    assert!(!by_tid("t_nostop").pruned);
    assert_eq!(
        by_tid("t_shift").cds,
        vec![(sh_c1_start, sh_true_d - 1), (sh_c2_start, sh_c2_end)]
    );
    assert_eq!(by_tid("t_del").cds, vec![(del_c1_start, del_c2_end)]);
    assert_eq!(
        by_tid("t_ins").cds,
        vec![(ins_start, ins_c1_end), (ins_c2_start, ins_end)]
    );
    assert!(stats.boundaries_shifted >= 1);
    assert_eq!(stats.repaired_tx, 3);
}
