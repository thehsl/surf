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

struct Model {
    tid: String,
    exons: Vec<Span>,
    cds: Vec<Span>,
    utr5: Vec<Span>,
    utr3: Vec<Span>,
    source: &'static str,
}

fn cds_phases(cds: &[Span], strand: &str) -> Vec<&'static str> {
    let mut phases = vec!["0"; cds.len()];
    let mut cum: i64 = 0;
    if strand == "-" {
        for (idx, &(a, b)) in cds.iter().enumerate().rev() {
            phases[idx] = match (3 - (cum % 3)) % 3 {
                0 => "0",
                1 => "1",
                _ => "2",
            };
            cum += b - a + 1;
        }
    } else {
        for (idx, &(a, b)) in cds.iter().enumerate() {
            phases[idx] = match (3 - (cum % 3)) % 3 {
                0 => "0",
                1 => "1",
                _ => "2",
            };
            cum += b - a + 1;
        }
    }
    phases
}

pub fn build_output_records(transcripts: &[Transcript]) -> Vec<GffRecord> {
    let mut gene_index: HashMap<(String, String, String), usize> = HashMap::new();
    let mut by_gene: Vec<((String, String, String), Vec<Model>)> = Vec::new();
    let mut seen_chains: HashSet<(String, String, Vec<Span>)> = HashSet::new();

    for tr in transcripts {
        let cds = tr.cds.clone();
        let exons = if !tr.exon.is_empty() {
            tr.exon.clone()
        } else {
            cds.clone()
        };
        let key_spans = if !cds.is_empty() { &cds } else { &exons };
        if key_spans.is_empty() {
            continue;
        }
        let chain_key = (tr.seqid.clone(), tr.strand.clone(), key_spans.clone());
        if !seen_chains.insert(chain_key) {
            continue;
        }

        let gkey = (tr.seqid.clone(), tr.strand.clone(), tr.gid.clone());
        let model = Model {
            tid: tr.tid.clone(),
            exons,
            cds,
            utr5: tr.utr5.clone(),
            utr3: tr.utr3.clone(),
            source: "surfboard",
        };
        if let Some(&idx) = gene_index.get(&gkey) {
            by_gene[idx].1.push(model);
        } else {
            let idx = by_gene.len();
            gene_index.insert(gkey.clone(), idx);
            by_gene.push((gkey, vec![model]));
        }
    }

    let mut records: Vec<GffRecord> = Vec::new();
    for ((seqid, strand, gid), group) in by_gene {
        let g_start = group
            .iter()
            .flat_map(|m| m.exons.iter().map(|&(a, _)| a))
            .min()
            .unwrap();
        let g_end = group
            .iter()
            .flat_map(|m| m.exons.iter().map(|&(_, b)| b))
            .max()
            .unwrap();

        records.push(GffRecord {
            seqid: seqid.clone(),
            source: "surfboard",
            feature: "gene",
            start: g_start,
            end: g_end,
            score: ".",
            strand: strand.clone(),
            phase: ".",
            id: gid.clone(),
            parent: None,
        });

        for m in group {
            let m_start = m.exons.iter().map(|&(a, _)| a).min().unwrap();
            let m_end = m.exons.iter().map(|&(_, b)| b).max().unwrap();
            records.push(GffRecord {
                seqid: seqid.clone(),
                source: m.source,
                feature: "mRNA",
                start: m_start,
                end: m_end,
                score: ".",
                strand: strand.clone(),
                phase: ".",
                id: m.tid.clone(),
                parent: Some(gid.clone()),
            });

            type FeatureGroup<'a> = (
                &'static str,
                &'static str,
                &'a [Span],
                Option<&'a [&'static str]>,
            );
            let phases = cds_phases(&m.cds, &strand);
            let feature_groups: [FeatureGroup<'_>; 4] = [
                ("exon", "exon", &m.exons, None),
                ("five_prime_UTR", "utr5", &m.utr5, None),
                ("CDS", "cds", &m.cds, Some(&phases)),
                ("three_prime_UTR", "utr3", &m.utr3, None),
            ];

            for (feature, tag, spans, ph) in feature_groups {
                for (idx, &(a, b)) in spans.iter().enumerate() {
                    let one_based = idx + 1;
                    records.push(GffRecord {
                        seqid: seqid.clone(),
                        source: m.source,
                        feature,
                        start: a,
                        end: b,
                        score: ".",
                        strand: strand.clone(),
                        phase: ph.map(|p| p[idx]).unwrap_or("."),
                        id: format!("{}.{}.{}", m.tid, tag, one_based),
                        parent: Some(m.tid.clone()),
                    });
                }
            }
        }
    }

    records.sort_by(|a, b| {
        a.seqid
            .cmp(&b.seqid)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| feature_order(a.feature).cmp(&feature_order(b.feature)))
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| a.id.cmp(&b.id))
    });
    records
}
