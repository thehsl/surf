use std::io::Cursor;
use std::path::PathBuf;

use surf::eval::evaluate_splicing;
use surf::gff3::{SpliceSites, Tx, merge, parse_attributes, parse_gff3_from};
use surf::haar::{ComplexMapping, WaveletBank, WaveletConfig, wavelet_kernel};
use surf::io::{
    TextReader, TextWriter, compute_cds_phases, write_bed, write_bed_to, write_gff3_to,
};
use surf::mlp::{RowSource, fit_mlp};
use surf::seq::{
    Genome, Strand, StrandSeqs, base_code, orient_interval, read_fasta, read_fasta_from, revcomp,
};
use surf::splice::{predict_self, refine_dataset, run_study};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("surf_test_{}_{}", std::process::id(), name))
}

fn make_tx(
    seqid: &str,
    strand: Strand,
    gid: &str,
    tid: &str,
    span: (i64, i64),
    introns: Vec<(i64, i64)>,
) -> Tx {
    Tx {
        seqid: seqid.into(),
        strand,
        source: "src".into(),
        gid: gid.into(),
        tid: tid.into(),
        tx_feature: "mRNA".into(),
        score: ".".into(),
        tx_span: Some(span),
        cds: Vec::new(),
        exons: Vec::new(),
        utr5: Vec::new(),
        utr3: Vec::new(),
        raw_introns: introns,
        raw_lines: Vec::new(),
        modified: false,
    }
}

#[test]
fn test_seq_strand_and_intervals() {
    let seq: Vec<u8> = b"ACGTNacgt".iter().map(|&b| base_code(b)).collect();
    assert_eq!(seq, vec![0, 1, 2, 3, 4, 0, 1, 2, 3]);
    assert_eq!(revcomp(&[0, 1, 2, 3, 4]), vec![4, 0, 1, 2, 3]);
    assert_eq!(Strand::parse("+"), Some(Strand::Plus));
    assert_eq!(Strand::parse("-"), Some(Strand::Minus));
    assert_eq!(Strand::parse("."), None);
    for strand in [Strand::Plus, Strand::Minus] {
        let (ts, te) = orient_interval(120, 164, strand, 1000);
        assert_eq!(orient_interval(ts, te, strand, 1000), (120, 164));
    }
}

#[test]
fn test_fasta_stream_and_gzip_roundtrip() {
    let mut mem = Cursor::new(&b">s1\nACGT\n"[..]);
    assert_eq!(read_fasta_from(&mut mem, "mem").unwrap()["s1"].len(), 4);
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
fn test_gff3_unified_and_bed_roundtrip() {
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
         chr1\tsrc\texon\t200\t250\t.\t-\t.\tParent=t2\n\
         chr1\tsrc\tgene\t300\t600\t.\t+\t.\tID=g_nc\n\
         chr1\tsrc\tlnc_RNA\t300\t600\t.\t+\t.\tID=nc1;Parent=g_nc\n\
         chr1\tsrc\texon\t300\t380\t.\t+\t.\tParent=nc1\n\
         chr1\tsrc\texon\t500\t600\t.\t+\t.\tParent=nc1\n\
         chr1\tsrc\ttranscript\t700\t1000\t.\t+\t.\tID=utr_tx;Parent=g_utr\n\
         chr1\tsrc\tCDS\t850\t1000\t.\t+\t0\tParent=utr_tx\n\
         chr1\tsrc\tintron\t750\t820\t.\t+\t.\tParent=utr_tx\n";
    let ds = parse_gff3_from(&mut Cursor::new(raw_gff.as_bytes()), "mem").unwrap();
    let t1 = ds.txs.iter().find(|t| t.tid == "t1").unwrap();
    assert_eq!(t1.span(), (1, 150));
    assert_eq!(t1.introns(), vec![(31, 59), (101, 119)]);
    let nc1 = ds.txs.iter().find(|t| t.tid == "nc1").unwrap();
    assert_eq!(nc1.introns(), vec![(381, 499)]);
    let utr_tx = ds.txs.iter().find(|t| t.tid == "utr_tx").unwrap();
    assert!(utr_tx.span().0 < 750 && utr_tx.span().1 >= 1000);

    let sites = vec![
        SpliceSites {
            tx: t1,
            donors: vec![31, 101],
            acceptors: vec![59, 119],
        },
        SpliceSites {
            tx: &ds.txs[1],
            donors: vec![31],
            acceptors: vec![59],
        },
    ];
    let mut buf = Vec::new();
    write_bed_to(&mut buf, &sites, "mem").unwrap();
    let expected = "chr1\t30\t31\tg1.5ss1\t.\t+\n\
                    chr1\t58\t59\tg1.3ss1\t.\t+\n\
                    chr1\t100\t101\tg1.5ss2\t.\t+\n\
                    chr1\t118\t119\tg1.3ss2\t.\t+\n";
    assert_eq!(String::from_utf8(buf).unwrap(), expected);

    let out_gz = temp_path("roundtrip.surf.bed.gz");
    write_bed(&out_gz, &sites).unwrap();
    let mut reader = TextReader::open(&out_gz).unwrap();
    let (mut back, mut line) = (String::new(), String::new());
    while reader.reader().read_line(&mut line).unwrap() > 0 {
        back.push_str(&line);
        line.clear();
    }
    reader.finish().unwrap();
    let _ = std::fs::remove_file(&out_gz);
    assert_eq!(back, expected);
}

#[test]
fn test_one_cycle_wavelet_and_complex_mappings() {
    for n in [2usize, 3, 4, 5, 8, 16] {
        let k = wavelet_kernel(n);
        assert_eq!(k.len(), n);
        let sum_re: f64 = k.iter().map(|v| v[0]).sum();
        let sum_im: f64 = k.iter().map(|v| v[1]).sum();
        let norm2: f64 = k.iter().map(|v| v[0] * v[0] + v[1] * v[1]).sum();
        assert!(sum_re.abs() < 1e-12 && sum_im.abs() < 1e-12);
        assert!((norm2 - 1.0).abs() < 1e-12);
    }
    assert_eq!(ComplexMapping::parse("mk"), Some(ComplexMapping::Mk));
    assert_eq!(ComplexMapping::parse("WS"), Some(ComplexMapping::Ws));
    assert_eq!(ComplexMapping::parse("ry"), Some(ComplexMapping::Ry));
    assert_eq!(ComplexMapping::parse("bad"), None);

    let seq: Vec<u8> = b"ACGTACGTTTGGCCAA".iter().map(|&b| base_code(b)).collect();
    for (m, pair_a, pair_b) in [
        (ComplexMapping::Mk, (0, 1), (2, 3)),
        (ComplexMapping::Ws, (0, 3), (1, 2)),
        (ComplexMapping::Ry, (0, 2), (1, 3)),
    ] {
        let a = m.map_base(pair_a.0);
        let b = m.map_base(pair_a.1);
        let c = m.map_base(pair_b.0);
        let d = m.map_base(pair_b.1);
        assert!((a[0] + b[0]).abs() < 1e-12 && (a[1] + b[1]).abs() < 1e-12);
        assert!((c[0] + d[0]).abs() < 1e-12 && (c[1] + d[1]).abs() < 1e-12);
        let bank = WaveletBank::new(&WaveletConfig {
            sizes: vec![4],
            mapping: Some(m),
        });
        let mut z = [0.0; 2];
        bank.eval_at(&seq, 6, true, &mut z);
        let z_direct_re = (-m.map_base(seq[4])[0] - m.map_base(seq[5])[1]
            + m.map_base(seq[8])[0]
            + m.map_base(seq[9])[1])
            * 0.5;
        assert!((z[0] - z_direct_re).abs() < 1e-12);
    }
    let ortho_bank = WaveletBank::new(&WaveletConfig {
        sizes: vec![4],
        mapping: None,
    });
    let (mut o, mut o_unex) = ([0.0; 6], [0.0; 6]);
    ortho_bank.eval_at(&seq, 6, true, &mut o);
    ortho_bank.eval_at(&seq, 6, false, &mut o_unex);
    assert!(o.iter().all(|v| v.is_finite()));
    assert!((o[0] - o_unex[0]).abs() > 1e-6 || (o[1] - o_unex[1]).abs() > 1e-6);

    let mut masked = [1.0; 6];
    ortho_bank.eval_at(&[4u8; 32], 16, true, &mut masked);
    assert!(masked.iter().all(|&v| v == 0.0));
}

#[test]
fn test_splice_study_sites_only() {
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
        txs.push(make_tx(
            "chr1",
            Strand::Plus,
            &format!("g{g}"),
            &format!("t{g}"),
            (start, end),
            vec![(i1_start, i1_end)],
        ));
    }

    let mut genome = Genome::new();
    genome.insert("chr1".into(), seq.iter().map(|&b| base_code(b)).collect());
    let tx_seqs = StrandSeqs::new(&genome);
    let default_cfg = WaveletConfig::default();
    let rep = run_study(&txs, &tx_seqs, &default_cfg);
    assert_eq!(rep.n_genes, 20);
    assert!(rep.ss5.f1() >= 0.9 && rep.ss3.f1() >= 0.9 && rep.ss_all.f1() >= 0.9);
    let rep_text = rep.to_string();
    assert!(
        rep_text.contains("genes: 20")
            && rep_text.contains("5ss")
            && rep_text.contains("3ss")
            && rep_text.contains("all-ss")
    );
    assert!(!rep_text.contains("intron"));

    let self_pred = predict_self(&txs, &tx_seqs, &default_cfg);
    assert_eq!(self_pred.len(), 20);
    assert_eq!(self_pred[0].donors, vec![txs[0].raw_introns[0].0]);
    assert_eq!(self_pred[0].acceptors, vec![txs[0].raw_introns[0].1]);

    let (i1_start, i1_end) = txs[0].raw_introns[0];
    let mut mixed = txs.clone();
    mixed[0] = make_tx(
        "chr1",
        Strand::Plus,
        "g0",
        "t0",
        (txs[0].span().0, i1_start + 10),
        vec![],
    );
    let p_d = predict_self(&mixed, &tx_seqs, &default_cfg);
    assert!(p_d[0].acceptors.is_empty());
    mixed[0] = make_tx(
        "chr1",
        Strand::Plus,
        "g0",
        "t0",
        (i1_end - 10, txs[0].span().1),
        vec![],
    );
    let p_a = predict_self(&mixed, &tx_seqs, &default_cfg);
    assert!(p_a[0].donors.is_empty());

    let w_cfg = WaveletConfig {
        sizes: vec![4, 8, 16],
        mapping: Some(ComplexMapping::Mk),
    };
    let w_rep = run_study(&txs, &tx_seqs, &w_cfg);
    assert_eq!(w_rep.n_genes, 20);
    assert!(w_rep.ss_all.f1() >= 0.9);

    let custom_truth = make_tx("chr1", Strand::Plus, "g0", "t0", (1, 100), vec![(10, 25)]);
    let custom_pred = vec![SpliceSites {
        tx: &custom_truth,
        donors: vec![10, 40],
        acceptors: vec![25],
    }];
    let ev = evaluate_splicing(&[&custom_truth], &custom_pred);
    assert_eq!((ev.ss5.tp, ev.ss5.fp, ev.ss3.f1()), (1, 1, 1.0));
    let mut multi_buf = Vec::new();
    write_bed_to(&mut multi_buf, &custom_pred, "mem").unwrap();
    assert_eq!(String::from_utf8(multi_buf).unwrap().lines().count(), 3);

    let rev_genome: Genome = genome
        .iter()
        .map(|(k, v)| (k.clone(), revcomp(v)))
        .collect();
    let seq_len = genome["chr1"].len() as i64;
    let rev_txs: Vec<Tx> = txs
        .iter()
        .map(|tr| {
            let (s, e) = tr.span();
            make_tx(
                &tr.seqid,
                Strand::Minus,
                &tr.gid,
                &tr.tid,
                orient_interval(s, e, Strand::Minus, seq_len),
                tr.raw_introns
                    .iter()
                    .map(|&(a, b)| orient_interval(a, b, Strand::Minus, seq_len))
                    .collect(),
            )
        })
        .collect();
    let rev_pred = predict_self(&rev_txs, &StrandSeqs::new(&rev_genome), &default_cfg);
    assert_eq!(rev_pred[0].donors, vec![rev_txs[0].raw_introns[0].1]);
    assert_eq!(rev_pred[0].acceptors, vec![rev_txs[0].raw_introns[0].0]);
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
    let mut ds = parse_gff3_from(&mut Cursor::new(raw.as_bytes()), "mem").unwrap();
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
    assert!(text.contains("five_prime_UTR\t1\t20") && text.contains("CDS\t150\t180\t.\t+\t1"));

    let mut genome = Genome::new();
    genome.insert("c1".into(), vec![0u8; 300]);
    ds.txs[0].modified = false;
    let stats = refine_dataset(
        &mut ds,
        &StrandSeqs::new(&genome),
        &WaveletConfig::default(),
    );
    assert!(stats.passed_through && stats.repaired_tx == 0 && !ds.txs[0].modified);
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

    let add_bad = |seq: &mut Vec<u8>,
                   gff: &mut String,
                   name: &str,
                   start: &[u8],
                   stop: &[u8],
                   d: &[u8],
                   a: &[u8]| {
        seq.extend_from_slice(&flank);
        let c1_s = seq.len() as i64 + 1;
        seq.extend_from_slice(start);
        seq.extend_from_slice(intron_body);
        let c1_e = seq.len() as i64;
        seq.extend_from_slice(d);
        seq.extend_from_slice(exon_pre);
        seq.extend_from_slice(a);
        let c2_s = seq.len() as i64 + 1;
        seq.extend_from_slice(intron_body);
        seq.extend_from_slice(stop);
        let c2_e = seq.len() as i64;
        seq.extend_from_slice(&flank);
        gff.push_str(&format!(
            "c1\tsrc\tgene\t{c1_s}\t{c2_e}\t.\t+\t.\tID=g_{name}\n\
             c1\tsrc\tmRNA\t{c1_s}\t{c2_e}\t.\t+\t.\tID=t_{name};Parent=g_{name}\n\
             c1\tsrc\tCDS\t{c1_s}\t{c1_e}\t.\t+\t0\tParent=t_{name}\n\
             c1\tsrc\tCDS\t{c2_s}\t{c2_e}\t.\t+\t0\tParent=t_{name}\n"
        ));
        ((c1_s, c1_e), (c2_s, c2_e))
    };

    let (gc_c1, gc_c2) = add_bad(&mut seq, &mut gff, "gcag", b"ATG", b"TAA", b"GCAAGT", b"AG");
    let _ = add_bad(
        &mut seq, &mut gff, "noatg", b"CTG", b"TAA", b"GCAAGT", b"AG",
    );
    let _ = add_bad(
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
    let mut ds = parse_gff3_from(&mut Cursor::new(gff.as_bytes()), "mem").unwrap();
    let stats = refine_dataset(
        &mut ds,
        &StrandSeqs::new(&genome),
        &WaveletConfig::default(),
    );
    assert!(!stats.passed_through);

    let by_tid = |tid: &str| ds.txs.iter().find(|t| t.tid == tid).unwrap();
    assert!(
        !by_tid("t0").modified
            && !by_tid("t_gcag").modified
            && !by_tid("t_noatg").modified
            && !by_tid("t_nostop").modified
    );
    assert_eq!(by_tid("t_gcag").cds, vec![gc_c1, gc_c2]);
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
