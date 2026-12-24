use std::collections::HashMap;
use std::io::Cursor;
use std::path::PathBuf;

use surf::gff3::{ModTx, merge, parse_attributes, rewrite_gff3_from, scan_cds_gff3_from};
use surf::haar::{ComplexMapping, WaveletBank, WaveletConfig, wavelet_kernel};
use surf::io::{TextWriter, compute_cds_phases};
use surf::seq::{
    Genome, PackedSeq, Strand, base_code, orient_interval, read_fasta, read_fasta_from, revcomp,
};
use surf::splice::{gene_crf_nll_and_grad, refine_gff3, refine_txs, viterbi_decode};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("surf_test_{}_{}", std::process::id(), name))
}

#[test]
fn test_seq_packed_window_and_intervals() {
    let raw: Vec<u8> = b"ACGTNacgtTTGGCCAAaacg"
        .iter()
        .map(|&b| base_code(b))
        .collect();
    assert_eq!(
        raw,
        vec![
            0, 1, 2, 3, 4, 0, 1, 2, 3, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 1, 2
        ]
    );
    let packed = PackedSeq::from_codes(&raw);
    assert_eq!(packed.len(), raw.len());
    for (i, &expected) in raw.iter().enumerate() {
        assert_eq!(packed.get(i), expected);
    }
    let full_rev = revcomp(&raw);
    assert_eq!(revcomp(&[0, 1, 2, 3, 4]), vec![4, 0, 1, 2, 3]);
    assert_eq!(Strand::parse("+"), Some(Strand::Plus));
    assert_eq!(Strand::parse("-"), Some(Strand::Minus));
    assert_eq!(Strand::parse("."), None);
    let len = raw.len() as i64;
    let mut buf = Vec::new();
    for strand in [Strand::Plus, Strand::Minus] {
        for &(s, e) in &[(1, 5), (4, 12), (16, len)] {
            let (ts, te) = orient_interval(s, e, strand, len);
            assert_eq!(orient_interval(ts, te, strand, len), (s, e));
            let (ls, le) = packed.extract_window(s, e, strand, 4, &mut buf);
            let src = if strand == Strand::Plus {
                &raw
            } else {
                &full_rev
            };
            assert_eq!(
                &buf[(ls - 1) as usize..le as usize],
                &src[(s - 1) as usize..e as usize]
            );
            let left_avail = (s - 1).min(4) as usize;
            let right_avail = (len - e).min(4) as usize;
            assert_eq!(
                &buf[(ls - 1) as usize - left_avail..(ls - 1) as usize],
                &src[(s - 1) as usize - left_avail..(s - 1) as usize]
            );
            assert_eq!(
                &buf[le as usize..le as usize + right_avail],
                &src[e as usize..e as usize + right_avail]
            );
        }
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
    assert_eq!(
        genome["chr2"],
        PackedSeq::from_codes(&[0, 1, 2, 3, 0, 1, 2, 3])
    );
    assert_eq!(genome["chr1"], PackedSeq::from_codes(&[3, 3, 0, 0, 4, 4]));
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
fn test_gff3_streaming_rewrite_shared_parent_and_passthrough() {
    assert_eq!(
        merge(&[(10, 20), (1, 5), (6, 9), (25, 30)]),
        vec![(1, 20), (25, 30)]
    );
    let attrs = parse_attributes("123ID=tx%201;Parent=gene%3A1;Note=hello%2Bworld");
    assert_eq!(attrs.get("ID").map(String::as_str), Some("tx 1"));
    assert_eq!(attrs.get("Parent").map(String::as_str), Some("gene:1"));
    assert_eq!(
        compute_cds_phases(&[(51, 97), (150, 180)], Strand::Plus),
        vec![0, 1]
    );
    assert_eq!(
        compute_cds_phases(&[(51, 97), (150, 180)], Strand::Minus),
        vec![2, 0]
    );

    let raw = "##gff-version 3\n\
        c1\tsrc\tgene\t1\t200\t.\t+\t.\tID=g1\n\
        c1\tsrc\tmRNA\t1\t200\t.\t+\t.\tID=t1;Parent=g1\n\
        c1\tsrc\texon\t1\t20\t.\t+\t.\tParent=t1\n\
        c1\tsrc\tfive_prime_UTR\t1\t20\t.\t+\t.\tParent=t1\n\
        c1\tsrc\texon\t40\t100\t.\t+\t.\tParent=t1,t2\n\
        c1\tsrc\tfive_prime_UTR\t40\t50\t.\t+\t.\tParent=t1\n\
        c1\tsrc\tCDS\t51\t100\t.\t+\t0\tParent=t1\n\
        c1\tsrc\texon\t150\t200\t.\t+\t.\tParent=t1\n\
        c1\tsrc\tCDS\t150\t180\t.\t+\t1\tParent=t1\n\
        c1\tsrc\tthree_prime_UTR\t181\t200\t.\t+\t.\tParent=t1\n\
        c1\tsrc\tmRNA\t40\t200\t.\t+\t.\tID=t2;Parent=g1\n\
        c1\tsrc\tCDS\t51\t100\t.\t+\t0\tParent=t2\n\
        c1\tsrc\tCDS\t150\t180\t.\t+\t1\tParent=t2\n\
        ###\n\
        c1\tsrc\tlnc_RNA\t300\t400\t.\t+\t.\tID=nc1\n";

    let txs = scan_cds_gff3_from(&mut Cursor::new(raw.as_bytes()), "mem").unwrap();
    assert_eq!(txs.len(), 2);
    assert_eq!(txs[0].tid, "t1");
    assert_eq!(txs[1].tid, "t2");

    let mut modified = HashMap::new();
    modified.insert(
        "t1".to_owned(),
        ModTx {
            old_lo: 51,
            old_hi: 180,
            new_cds: vec![(51, 97), (150, 180)],
            old_exons: Vec::new(),
            meta: None,
        },
    );
    let mut out = Vec::new();
    rewrite_gff3_from(
        &mut Cursor::new(raw.as_bytes()),
        &mut out,
        modified,
        "mem",
        "out",
    )
    .unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("exon\t40\t100\t.\t+\t.\tParent=t2"));
    assert!(text.contains("exon\t40\t97\t.\t+\t.\tID=t1.exon.2;Parent=t1"));
    assert!(text.contains("exon\t150\t200\t.\t+\t.\tID=t1.exon.3;Parent=t1"));
    assert!(text.contains("CDS\t51\t97\t.\t+\t0\tID=t1.CDS.1;Parent=t1"));
    assert!(text.contains("CDS\t150\t180\t.\t+\t1\tID=t1.CDS.2;Parent=t1"));
    assert!(text.contains("five_prime_UTR\t1\t20\t.\t+\t.\tParent=t1"));
    assert!(text.contains("lnc_RNA\t300\t400"));

    let mut genome = Genome::new();
    genome.insert("c1".into(), PackedSeq::from_codes(&vec![0u8; 300]));
    let (empty_mods, stats) = refine_txs(&txs, &genome, &WaveletConfig::default(), 0.0);
    assert!(stats.passed_through && stats.repaired_tx == 0 && empty_mods.is_empty());
}

#[test]
fn test_refine_gt_ag_only_multistrand_and_whole_genome_file() {
    let mut seq1 = Vec::new();
    let mut gff = String::from("##gff-version 3\n");
    let exon_pre = b"GCCGCCGCCGCCGCCGCCGCCGCCGCCGTGCCGGCCGCCGCCGCCGCCGCCGCCGCCGCC";
    let exon_post = b"GCCGCCGCCGCCGCCGCCGCCGCCGCCCAGGCCGCCGCCGCCGCCGCCGCCGCCGCC";
    let intron_body = b"ATATATATATATATATATATATGTATATATATATATATATAGATATATATATATATATAT";
    let flank = vec![b'A'; 80];

    for g in 0..120 {
        seq1.extend_from_slice(&flank);
        let c1_start = seq1.len() as i64 + 1;
        seq1.extend_from_slice(if g < 5 { b"ATG" } else { b"CTG" });
        seq1.extend_from_slice(exon_pre);
        seq1.extend_from_slice(b"CAG");
        let c1_end = seq1.len() as i64;
        seq1.extend_from_slice(b"GTAAGT");
        seq1.extend_from_slice(intron_body);
        seq1.extend_from_slice(b"TTTTTTTCAG");
        let c2_start = seq1.len() as i64 + 1;
        seq1.extend_from_slice(exon_post);
        seq1.extend_from_slice(if g < 5 { b"TAA" } else { b"CCC" });
        let c2_end = seq1.len() as i64;
        seq1.extend_from_slice(&flank);
        gff.push_str(&format!(
            "c1\tsrc\tgene\t{c1_start}\t{c2_end}\t.\t+\t.\tID=g{g}\n\
             c1\tsrc\tmRNA\t{c1_start}\t{c2_end}\t.\t+\t.\tID=t{g};Parent=g{g}\n\
             c1\tsrc\tCDS\t{c1_start}\t{c1_end}\t.\t+\t0\tParent=t{g}\n\
             c1\tsrc\tCDS\t{c2_start}\t{c2_end}\t.\t+\t0\tParent=t{g}\n###\n"
        ));
    }

    for g in 0..40 {
        seq1.extend_from_slice(&flank);
        let s = seq1.len() as i64 + 1;
        seq1.extend_from_slice(b"CTG");
        seq1.extend_from_slice(exon_pre);
        seq1.extend_from_slice(exon_post);
        seq1.extend_from_slice(b"CCC");
        let e = seq1.len() as i64;
        seq1.extend_from_slice(&flank);
        gff.push_str(&format!(
            "c1\tsrc\tgene\t{s}\t{e}\t.\t+\t.\tID=g_se{g}\n\
             c1\tsrc\tmRNA\t{s}\t{e}\t.\t+\t.\tID=t_se{g};Parent=g_se{g}\n\
             c1\tsrc\tCDS\t{s}\t{e}\t.\t+\t0\tParent=t_se{g}\n###\n"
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
             c1\tsrc\tCDS\t{c2_s}\t{c2_e}\t.\t+\t0\tParent=t_{name}\n###\n"
        ));
        ((c1_s, c1_e), (c2_s, c2_e))
    };

    let (gc_c1, gc_c2) = add_bad(
        &mut seq1, &mut gff, "gcag", b"ATG", b"TAA", b"GCAAGT", b"AG",
    );
    let _ = add_bad(
        &mut seq1, &mut gff, "noatg", b"CTG", b"TAA", b"GCAAGT", b"AG",
    );
    let _ = add_bad(
        &mut seq1, &mut gff, "nostop", b"ATG", b"CCC", b"GCAAGT", b"AG",
    );

    seq1.extend_from_slice(&flank);
    let sh_c1_start = seq1.len() as i64 + 1;
    seq1.extend_from_slice(b"ATG");
    seq1.extend_from_slice(&exon_pre[..27]);
    let sh_c1_end = seq1.len() as i64;
    seq1.extend_from_slice(b"GTGCCGGCCGCCGCCGCCGCCGCCGCCGCCGCCCAG");
    let sh_true_d = seq1.len() as i64 + 1;
    seq1.extend_from_slice(b"GTAAGT");
    seq1.extend_from_slice(intron_body);
    seq1.extend_from_slice(b"TTTTTTTCAG");
    let sh_c2_start = seq1.len() as i64 + 1;
    seq1.extend_from_slice(exon_post);
    seq1.extend_from_slice(b"TAA");
    let sh_c2_end = seq1.len() as i64;
    seq1.extend_from_slice(&flank);
    gff.push_str(&format!(
        "c1\tsrc\tgene\t{sh_c1_start}\t{sh_c2_end}\t.\t+\t.\tID=g_shift\n\
         c1\tsrc\tmRNA\t{sh_c1_start}\t{sh_c2_end}\t.\t+\t.\tID=t_shift;Parent=g_shift\n\
         c1\tsrc\tCDS\t{sh_c1_start}\t{sh_c1_end}\t.\t+\t0\tParent=t_shift\n\
         c1\tsrc\tCDS\t{sh_c2_start}\t{sh_c2_end}\t.\t+\t0\tParent=t_shift\n###\n"
    ));

    seq1.extend_from_slice(&flank);
    let del_c1_start = seq1.len() as i64 + 1;
    seq1.extend_from_slice(b"ATG");
    seq1.extend_from_slice(b"ATATATATATATATATATATATAT");
    let del_c1_end = seq1.len() as i64;
    seq1.extend_from_slice(b"GTATATATATATATATATATATATATACAG");
    let del_c2_start = seq1.len() as i64 + 1;
    seq1.extend_from_slice(b"ATATATATATATATATATATATAT");
    seq1.extend_from_slice(b"TAA");
    let del_c2_end = seq1.len() as i64;
    seq1.extend_from_slice(&flank);
    gff.push_str(&format!(
        "c1\tsrc\tmRNA\t{del_c1_start}\t{del_c2_end}\t.\t+\t.\tID=t_del;Parent=g0\n\
         c1\tsrc\tCDS\t{del_c1_start}\t{del_c1_end}\t.\t+\t0\tParent=t_del\n\
         c1\tsrc\tCDS\t{del_c2_start}\t{del_c2_end}\t.\t+\t0\tParent=t_del\n###\n"
    ));

    seq1.extend_from_slice(&flank);
    let ins_start = seq1.len() as i64 + 1;
    seq1.extend_from_slice(b"ATG");
    seq1.extend_from_slice(exon_pre);
    seq1.extend_from_slice(b"CAG");
    let ins_c1_end = seq1.len() as i64;
    seq1.extend_from_slice(b"GTAAGT");
    seq1.extend_from_slice(intron_body);
    seq1.extend_from_slice(b"ATTTTTTTTCAG");
    let ins_c2_start = seq1.len() as i64 + 1;
    seq1.extend_from_slice(exon_post);
    seq1.extend_from_slice(b"TAA");
    let ins_end = seq1.len() as i64;
    seq1.extend_from_slice(&flank);
    gff.push_str(&format!(
        "c1\tsrc\tgene\t{ins_start}\t{ins_end}\t.\t+\t.\tID=g_ins\n\
         c1\tsrc\tmRNA\t{ins_start}\t{ins_end}\t.\t+\t.\tID=t_ins;Parent=g_ins\n\
         c1\tsrc\tCDS\t{ins_start}\t{ins_end}\t.\t+\t0\tParent=t_ins\n###\n"
    ));

    let mut ins_fwd = Vec::new();
    ins_fwd.extend_from_slice(&flank);
    let ms = ins_fwd.len() as i64 + 1;
    ins_fwd.extend_from_slice(b"ATG");
    ins_fwd.extend_from_slice(exon_pre);
    ins_fwd.extend_from_slice(b"CAG");
    let mc1_e = ins_fwd.len() as i64;
    ins_fwd.extend_from_slice(b"GTAAGT");
    ins_fwd.extend_from_slice(intron_body);
    ins_fwd.extend_from_slice(b"ATTTTTTTTCAG");
    let mc2_s = ins_fwd.len() as i64 + 1;
    ins_fwd.extend_from_slice(exon_post);
    ins_fwd.extend_from_slice(b"TAA");
    let me = ins_fwd.len() as i64;
    ins_fwd.extend_from_slice(&flank);
    let seq2_len = ins_fwd.len() as i64;
    let seq2_codes = revcomp(&ins_fwd.iter().map(|&b| base_code(b)).collect::<Vec<_>>());
    let (m_lo, m_hi) = orient_interval(ms, me, Strand::Minus, seq2_len);
    let (m_e1_s, m_e1_e) = orient_interval(ms, mc1_e, Strand::Minus, seq2_len);
    let (m_e2_s, m_e2_e) = orient_interval(mc2_s, me, Strand::Minus, seq2_len);
    gff.push_str(&format!(
        "c2\tsrc\tgene\t{m_lo}\t{m_hi}\t.\t-\t.\tID=g_minus\n\
         c2\tsrc\tmRNA\t{m_lo}\t{m_hi}\t.\t-\t.\tID=t_minus;Parent=g_minus\n\
         c2\tsrc\tCDS\t{m_lo}\t{m_hi}\t.\t-\t0\tParent=t_minus\n###\n"
    ));

    let fa_path = temp_path("wg.fa");
    let gf_path = temp_path("wg.gff3");
    let out_path = temp_path("wg.out.gff3");
    {
        let mut fw = TextWriter::create(&fa_path).unwrap();
        writeln!(fw.writer(), ">c1\n{}", String::from_utf8(seq1).unwrap()).unwrap();
        let s2_str: String = seq2_codes
            .iter()
            .map(|&c| b"ACGTN"[c as usize] as char)
            .collect();
        writeln!(fw.writer(), ">c2\n{s2_str}\n>unused\nACGTACGT").unwrap();
        fw.finish().unwrap();
        let mut gw = TextWriter::create(&gf_path).unwrap();
        gw.writer().write_all(gff.as_bytes()).unwrap();
        gw.finish().unwrap();
    }

    let stats = refine_gff3(
        &fa_path,
        &gf_path,
        &out_path,
        &WaveletConfig::default(),
        0.0,
    )
    .unwrap();
    assert!(!stats.passed_through);
    assert_eq!(stats.repaired_tx, 4);
    assert!(stats.boundaries_shifted >= 1);

    let out_txs = scan_cds_gff3_from(
        &mut std::io::BufReader::new(std::fs::File::open(&out_path).unwrap()),
        "out",
    )
    .unwrap();
    let keep_out = temp_path("wg.keep.gff3");
    let keep_stats = refine_gff3(
        &fa_path,
        &gf_path,
        &keep_out,
        &WaveletConfig::default(),
        100.0,
    )
    .unwrap();
    assert!(!keep_stats.passed_through);
    let keep_txs = scan_cds_gff3_from(
        &mut std::io::BufReader::new(std::fs::File::open(&keep_out).unwrap()),
        "keep",
    )
    .unwrap();
    let _ = std::fs::remove_file(&fa_path);
    let _ = std::fs::remove_file(&gf_path);
    let _ = std::fs::remove_file(&out_path);
    let _ = std::fs::remove_file(&keep_out);
    let by_tid = |tid: &str| out_txs.iter().find(|t| t.tid == tid).unwrap();
    let keep_by_tid = |tid: &str| keep_txs.iter().find(|t| t.tid == tid).unwrap();
    assert_eq!(by_tid("t_gcag").cds, vec![gc_c1, gc_c2]);
    assert_eq!(
        by_tid("t_shift").cds,
        vec![(sh_c1_start, sh_true_d - 1), (sh_c2_start, sh_c2_end)]
    );
    assert_eq!(
        keep_by_tid("t_shift").cds,
        vec![(sh_c1_start, sh_c1_end), (sh_c2_start, sh_c2_end)]
    );
    assert_eq!(by_tid("t_del").cds, vec![(del_c1_start, del_c2_end)]);
    assert_eq!(
        keep_by_tid("t_del").cds,
        vec![(del_c1_start, del_c1_end), (del_c2_start, del_c2_end)]
    );
    assert_eq!(
        by_tid("t_ins").cds,
        vec![(ins_start, ins_c1_end), (ins_c2_start, ins_end)]
    );
    assert_eq!(
        by_tid("t_minus").cds,
        vec![(m_e2_s, m_e2_e), (m_e1_s, m_e1_e)]
    );
}

#[test]
fn test_crf_gradient_and_viterbi_exactness() {
    let g_len = 80i64;
    let gt_pos = [5i64, 15, 30, 48, 60];
    let ag_end = [12i64, 24, 42, 55, 72];
    let d_feat: Vec<f32> = vec![0.5, -0.3, -0.2, 0.7, 0.8, 0.1, -0.6, 0.4, 0.3, -0.5];
    let a_feat: Vec<f32> = vec![-0.1, 0.6, 0.4, -0.2, 0.9, -0.4, 0.2, 0.5, -0.7, 0.3];
    let truth = [(15i64, 24i64), (48, 55)];
    let mut w = vec![0.4, -0.3, 0.2, 0.5, 0.15, -0.02, -0.8, 0.1, -0.03];
    let mut g = vec![0.0; w.len()];
    let _ = gene_crf_nll_and_grad(
        g_len, &gt_pos, &ag_end, &d_feat, &a_feat, 2, &truth, &w, &mut g,
    );
    let eps = 1e-6;
    for k in 0..w.len() {
        let orig = w[k];
        let mut dummy = vec![0.0; w.len()];
        w[k] = orig + eps;
        let lp = gene_crf_nll_and_grad(
            g_len, &gt_pos, &ag_end, &d_feat, &a_feat, 2, &truth, &w, &mut dummy,
        );
        dummy.fill(0.0);
        w[k] = orig - eps;
        let lm = gene_crf_nll_and_grad(
            g_len, &gt_pos, &ag_end, &d_feat, &a_feat, 2, &truth, &w, &mut dummy,
        );
        w[k] = orig;
        let fd = (lp - lm) / (2.0 * eps);
        assert!(
            (g[k] - fd).abs() < 1e-6,
            "grad[{k}] analytic={} fd={fd}",
            g[k]
        );
    }

    let ds: Vec<f64> = d_feat
        .as_chunks::<2>()
        .0
        .iter()
        .map(|r| w[0] * r[0] as f64 + w[1] * r[1] as f64)
        .collect();
    let as_: Vec<f64> = a_feat
        .as_chunks::<2>()
        .0
        .iter()
        .map(|r| w[2] * r[0] as f64 + w[3] * r[1] as f64)
        .collect();
    let w_ex = [w[4], w[5]];
    let w_iv = [w[6], w[7], w[8]];
    let ex_s = |len: i64| {
        let l = (len as f64).ln();
        w_ex[0] * l + w_ex[1] * l * l
    };
    let iv_s = |len: i64| {
        let l = (len as f64).ln();
        w_iv[0] + w_iv[1] * l + w_iv[2] * l * l
    };
    let mut pairs = Vec::new();
    for (i, &s) in gt_pos.iter().enumerate() {
        for (j, &e) in ag_end.iter().enumerate() {
            if e >= s + 3 {
                pairs.push((i, j, s, e));
            }
        }
    }
    for &bonus in &[0.0, 1.5, 50.0] {
        let got = viterbi_decode(
            g_len, &gt_pos, &ag_end, &ds, &as_, w_ex, w_iv, &truth, bonus,
        );
        let mut best_sc = f64::NEG_INFINITY;
        let mut best_chain = Vec::new();
        for mask in 0u64..(1u64 << pairs.len()) {
            let mut chain = Vec::new();
            let mut ok = true;
            let mut prev_e = -1i64;
            let mut sc = 0.0;
            for (bit, &(i, j, s, e)) in pairs.iter().enumerate() {
                if (mask >> bit) & 1 == 0 {
                    continue;
                }
                if s <= prev_e + 1 {
                    ok = false;
                    break;
                }
                sc += ex_s(s - 1 - prev_e) + ds[i] + as_[j] + iv_s(e - s + 1);
                sc += if truth.contains(&(s, e)) {
                    bonus
                } else {
                    -bonus
                };
                chain.push((s, e));
                prev_e = e;
            }
            if ok {
                sc += ex_s(g_len - 1 - prev_e);
                if sc > best_sc {
                    best_sc = sc;
                    best_chain = chain;
                }
            }
        }
        assert_eq!(got, best_chain, "bonus={bonus}");
        if bonus == 50.0 {
            assert_eq!(got, truth);
        }
    }
}
