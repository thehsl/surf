use std::collections::{HashMap, HashSet};

use crate::gff3::{GffRecord, Span, Transcript};

fn feature_order(feature: &str) -> u8 {
    match feature {
        "gene" => 0,
        "mRNA" => 1,
        "exon" => 2,
        "five_prime_UTR" => 3,
        "CDS" => 4,
        "three_prime_UTR" => 5,
        _ => 9,
    }
}

fn cds_phases(cds: &[Span], strand: &str) -> Vec<&'static str> {
    let mut phases = vec!["0"; cds.len()];
    let mut cum: i64 = 0;
    let indices: Box<dyn Iterator<Item = usize>> = if strand == "-" {
        Box::new((0..cds.len()).rev())
    } else {
        Box::new(0..cds.len())
    };
    for idx in indices {
        phases[idx] = ["0", "1", "2"][((3 - (cum % 3)) % 3) as usize];
        cum += cds[idx].1 - cds[idx].0 + 1;
    }
    phases
}

pub fn build_output_records(transcripts: &[Transcript]) -> Vec<GffRecord> {
    type GeneKey = (String, String, String);
    let mut gene_index: HashMap<GeneKey, usize> = HashMap::new();
    let mut by_gene: Vec<(GeneKey, Vec<&Transcript>)> = Vec::new();
    let mut seen_chains: HashSet<(String, String, Vec<Span>)> = HashSet::new();

    for tr in transcripts {
        let key_spans = if !tr.cds.is_empty() {
            &tr.cds
        } else {
            &tr.exon
        };
        if key_spans.is_empty()
            || !seen_chains.insert((tr.seqid.clone(), tr.strand.clone(), key_spans.clone()))
        {
            continue;
        }
        let gkey = (tr.seqid.clone(), tr.strand.clone(), tr.gid.clone());
        if let Some(&idx) = gene_index.get(&gkey) {
            by_gene[idx].1.push(tr);
        } else {
            gene_index.insert(gkey.clone(), by_gene.len());
            by_gene.push((gkey, vec![tr]));
        }
    }

    let mut records = Vec::new();
    let push_rec = |recs: &mut Vec<GffRecord>,
                    seqid: &str,
                    feature: &'static str,
                    (start, end): Span,
                    strand: &str,
                    phase: &'static str,
                    id: String,
                    parent: Option<String>| {
        recs.push(GffRecord {
            seqid: seqid.to_owned(),
            source: "surfboard",
            feature,
            start,
            end,
            score: ".",
            strand: strand.to_owned(),
            phase,
            id,
            parent,
        });
    };

    fn exons_of(t: &Transcript) -> &[Span] {
        if !t.exon.is_empty() { &t.exon } else { &t.cds }
    }

    for ((seqid, strand, gid), group) in by_gene {
        let g_start = group
            .iter()
            .flat_map(|t| exons_of(t).iter().map(|s| s.0))
            .min()
            .unwrap();
        let g_end = group
            .iter()
            .flat_map(|t| exons_of(t).iter().map(|s| s.1))
            .max()
            .unwrap();
        push_rec(
            &mut records,
            &seqid,
            "gene",
            (g_start, g_end),
            &strand,
            ".",
            gid.clone(),
            None,
        );

        for tr in group {
            let ex = exons_of(tr);
            let m_start = ex.iter().map(|s| s.0).min().unwrap();
            let m_end = ex.iter().map(|s| s.1).max().unwrap();
            push_rec(
                &mut records,
                &seqid,
                "mRNA",
                (m_start, m_end),
                &strand,
                ".",
                tr.tid.clone(),
                Some(gid.clone()),
            );

            let phases = cds_phases(&tr.cds, &strand);
            let groups = [
                ("exon", "exon", ex, None),
                ("five_prime_UTR", "utr5", tr.utr5.as_slice(), None),
                ("CDS", "cds", tr.cds.as_slice(), Some(phases.as_slice())),
                ("three_prime_UTR", "utr3", tr.utr3.as_slice(), None),
            ];
            for (feat, tag, spans, ph) in groups {
                for (i, &sp) in spans.iter().enumerate() {
                    push_rec(
                        &mut records,
                        &seqid,
                        feat,
                        sp,
                        &strand,
                        ph.map_or(".", |p| p[i]),
                        format!("{}.{}.{}", tr.tid, tag, i + 1),
                        Some(tr.tid.clone()),
                    );
                }
            }
        }
    }

    records.sort_by(|a, b| {
        (
            &a.seqid,
            a.start,
            a.end,
            feature_order(a.feature),
            &a.strand,
            &a.id,
        )
            .cmp(&(
                &b.seqid,
                b.start,
                b.end,
                feature_order(b.feature),
                &b.strand,
                &b.id,
            ))
    });
    records
}
