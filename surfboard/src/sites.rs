use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use crate::gff3::{Span, Transcript, merge};
use crate::haar::HaarIndex;
use crate::logreg::{SiteFeatures, fit_logreg};
use crate::seq::{Genome, LUT, TxSeqs, to_tx_interval};

const BASES: [u8; 5] = *b"ACGTN";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    Acceptor,
    Donor,
}

#[derive(Clone, Debug)]
pub struct CandidateSite {
    pub seqid: String,
    pub strand: u8,
    pub tx_start: i64,
    pub role: Role,
    pub motif: [u8; 2],
    pub score: f64,
    pub post: f64,
    pub is_seed: bool,
}

pub type SeedKey = (String, u8, i64, Role, [u8; 2]);
pub type ValidPairs = HashSet<([u8; 2], [u8; 2])>;
pub type MergedSpans = HashMap<(String, u8), Vec<Span>>;

fn decode_motif_2(codes: &[u8], start_1based: i64) -> Option<[u8; 2]> {
    let idx = usize::try_from(start_1based - 1).ok()?;
    let pair = codes.get(idx..idx + 2)?;
    Some([BASES[pair[0] as usize], BASES[pair[1] as usize]])
}

pub fn scan_motif_in_spans(codes: &[u8], spans: &[Span], b0: u8, b1: u8) -> Vec<i64> {
    let n = codes.len() as i64;
    let mut out = Vec::new();
    for &(s0, s1) in spans {
        let lo = (s0 - 1).max(0) as usize;
        let hi = (s1 - 1).min(n - 1).max(0) as usize;
        for pos in lo..hi {
            if codes[pos] == b0 && codes[pos + 1] == b1 {
                out.push((pos + 1) as i64);
            }
        }
    }
    out
}

pub fn extract_seed_info(
    transcripts: &[Transcript],
    tx_seqs: &TxSeqs<'_>,
) -> (HashSet<SeedKey>, ValidPairs, MergedSpans) {
    let mut seed_sites = HashSet::new();
    let mut pair_counts: HashMap<([u8; 2], [u8; 2]), usize> = HashMap::new();
    let mut total_pairs = 0usize;
    let mut spans_by_ss: HashMap<(String, u8), Vec<Span>> = HashMap::new();

    for tr in transcripts {
        let strand = match tr.strand.as_str() {
            "+" => 0u8,
            "-" => 1u8,
            _ => continue,
        };
        let cds = if !tr.cds.is_empty() {
            &tr.cds
        } else {
            &tr.exon
        };
        if cds.is_empty() {
            continue;
        }
        let tx = tx_seqs.get(&tr.seqid, strand);
        let tx_len = tx.len() as i64;
        let mut tx_spans: Vec<Span> = cds
            .iter()
            .map(|&(a, b)| to_tx_interval(a, b - a + 1, strand, tx_len))
            .collect();
        tx_spans.sort_unstable();
        spans_by_ss
            .entry((tr.seqid.clone(), strand))
            .or_default()
            .push((tx_spans[0].0, tx_spans.last().unwrap().1));

        for pair in tx_spans.windows(2) {
            if pair[0].1 + 1 >= pair[1].0 {
                continue;
            }
            let (d_pos, a_pos) = (pair[0].1 + 1, pair[1].0 - 2);
            if let (Some(dm), Some(am)) = (decode_motif_2(tx, d_pos), decode_motif_2(tx, a_pos))
                && !dm.contains(&b'N')
                && !am.contains(&b'N')
            {
                seed_sites.insert((tr.seqid.clone(), strand, d_pos, Role::Donor, dm));
                seed_sites.insert((tr.seqid.clone(), strand, a_pos, Role::Acceptor, am));
                *pair_counts.entry((dm, am)).or_default() += 1;
                total_pairs += 1;
            }
        }
    }

    let min_pair = 1.max(total_pairs / 2000);
    let valid_pairs: ValidPairs = pair_counts
        .into_iter()
        .filter_map(|(p, c)| (c >= min_pair).then_some(p))
        .collect();

    let merged = spans_by_ss
        .into_iter()
        .map(|(k, v)| (k, merge(&v)))
        .collect();
    (seed_sites, valid_pairs, merged)
}

pub fn build_candidates(
    genome: &Genome,
    tx_seqs: &TxSeqs<'_>,
    seed_sites: &HashSet<SeedKey>,
    merged_by_ss: &MergedSpans,
) -> Vec<CandidateSite> {
    build_candidates_min(genome, tx_seqs, seed_sites, merged_by_ss, 0.0)
}

pub fn build_candidates_min(
    genome: &Genome,
    tx_seqs: &TxSeqs<'_>,
    seed_sites: &HashSet<SeedKey>,
    merged_by_ss: &MergedSpans,
    min_post: f64,
) -> Vec<CandidateSite> {
    let mut motif_counts: BTreeMap<(Role, [u8; 2]), usize> = BTreeMap::new();
    let mut role_totals: BTreeMap<Role, usize> = BTreeMap::new();
    for &(_, _, _, role, motif) in seed_sites {
        *motif_counts.entry((role, motif)).or_default() += 1;
        *role_totals.entry(role).or_default() += 1;
    }
    if motif_counts.is_empty() {
        return Vec::new();
    }

    let min_cnt = |r: Role| 2.max(role_totals.get(&r).copied().unwrap_or(0) / 2000);
    let mut motifs_by_role: BTreeMap<Role, Vec<[u8; 2]>> = BTreeMap::new();
    for (&(role, motif), &cnt) in &motif_counts {
        if cnt >= min_cnt(role) {
            motifs_by_role.entry(role).or_default().push(motif);
        }
    }

    let ss_list: Vec<(&str, u8, &[Span], HaarIndex)> = genome
        .order
        .iter()
        .flat_map(|seqid| {
            [0u8, 1u8].into_iter().filter_map(move |strand| {
                merged_by_ss
                    .get(&(seqid.clone(), strand))
                    .filter(|s| !s.is_empty())
                    .map(|s| (seqid.as_str(), strand, s.as_slice()))
            })
        })
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(seqid, strand, spans)| {
            let idx = HaarIndex::new(tx_seqs.get(seqid, strand));
            (seqid, strand, spans, idx)
        })
        .collect();

    let mut seed_pos_by_role: HashMap<(&str, u8, Role), HashSet<i64>> = HashMap::new();
    let mut sites = Vec::new();
    for (seqid, strand, pos, role, motif) in seed_sites {
        if motif_counts.get(&(*role, *motif)).copied().unwrap_or(0) >= min_cnt(*role) {
            seed_pos_by_role
                .entry((seqid.as_str(), *strand, *role))
                .or_default()
                .insert(*pos);
        } else {
            sites.push(CandidateSite {
                seqid: seqid.clone(),
                strand: *strand,
                tx_start: *pos,
                role: *role,
                motif: *motif,
                score: 0.0,
                post: 0.0,
                is_seed: true,
            });
        }
    }

    type Scanned<'a> = (&'a str, u8, &'a HaarIndex, Vec<i64>, Vec<[u8; 2]>);
    for (role, motifs) in motifs_by_role {
        let mut table = [[false; 5]; 5];
        for &m in &motifs {
            table[LUT[m[0] as usize] as usize][LUT[m[1] as usize] as usize] = true;
        }

        let scanned: Vec<Scanned<'_>> = ss_list
            .par_iter()
            .filter_map(|(seqid, strand, spans, idx)| {
                let tx = tx_seqs.get(seqid, *strand);
                let n = tx.len() as i64;
                let (mut tx_pos, mut tx_motifs) = (Vec::new(), Vec::new());
                for &(s0, s1) in *spans {
                    let lo = (s0 - 1).max(0) as usize;
                    let hi = (s1 - 1).min(n - 1).max(0) as usize;
                    for pos in lo..hi {
                        let (b0, b1) = (tx[pos] as usize, tx[pos + 1] as usize);
                        if table[b0][b1] {
                            tx_pos.push((pos + 1) as i64);
                            tx_motifs.push([BASES[b0], BASES[b1]]);
                        }
                    }
                }
                (!tx_pos.is_empty()).then_some((*seqid, *strand, idx, tx_pos, tx_motifs))
            })
            .collect();

        let total_n: usize = scanned.iter().map(|s| s.3.len()).sum();
        if total_n == 0 {
            continue;
        }

        let mut segments = Vec::with_capacity(scanned.len());
        let mut all_seed = Vec::with_capacity(total_n);
        let mut m_stats: HashMap<[u8; 2], (usize, usize)> = HashMap::new();
        let (mut offset, mut n_pos) = (0usize, 0usize);
        for (seqid, strand, idx, tx_pos, tx_motifs) in &scanned {
            segments.push((tx_seqs.get(seqid, *strand), *idx, tx_pos.as_slice(), offset));
            offset += tx_pos.len();
            let pset = seed_pos_by_role.get(&(*seqid, *strand, role));
            for (&p, &m) in tx_pos.iter().zip(tx_motifs.iter()) {
                let sd = pset.is_some_and(|s| s.contains(&p));
                n_pos += usize::from(sd);
                let e = m_stats.entry(m).or_default();
                if sd {
                    e.0 += 1;
                } else {
                    e.1 += 1;
                }
                all_seed.push(sd);
            }
        }

        let mat = SiteFeatures {
            segments: &segments,
            n_samples: total_n,
        };
        let n_neg = total_n - n_pos;
        let fitted = fit_logreg(&mat, &all_seed, 1.0);
        let pooled_prior = if n_pos >= 2 && n_neg >= 2 {
            (n_pos as f64 / n_neg as f64).ln()
        } else {
            0.0
        };
        let m_priors: HashMap<[u8; 2], f64> = m_stats
            .into_iter()
            .map(|(m, (mp, mn))| {
                let pr = if mp >= 1 && mn >= 1 {
                    (mp as f64 / mn as f64).ln()
                } else {
                    pooled_prior
                };
                (m, pr)
            })
            .collect();

        let mut row_off = 0usize;
        for (seqid, strand, _, tx_pos, tx_motifs) in &scanned {
            for i in 0..tx_pos.len() {
                let sd = all_seed[row_off + i];
                let m = tx_motifs[i];
                let (llr, p) = fitted.as_ref().map_or((0.0, 0.0), |(_, post)| {
                    let l = post[row_off + i] - pooled_prior;
                    (l, l + m_priors.get(&m).copied().unwrap_or(pooled_prior))
                });
                if sd || (fitted.is_some() && p > min_post) {
                    sites.push(CandidateSite {
                        seqid: (*seqid).to_owned(),
                        strand: *strand,
                        tx_start: tx_pos[i],
                        role,
                        motif: m,
                        score: if sd { llr } else { p },
                        post: p,
                        is_seed: sd,
                    });
                }
            }
            row_off += tx_pos.len();
        }
    }

    sites.sort_by(|a, b| {
        (&a.seqid, a.strand, a.tx_start, a.role).cmp(&(&b.seqid, b.strand, b.tx_start, b.role))
    });
    sites
}
