use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use rayon::prelude::*;

use crate::cwt::CwtKernels;
use crate::gff3::{Span, Transcript, merge};
use crate::logreg::{SiteFeatures, compute_mean_inv_std, fit_and_decision_function};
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
    pub is_seed: bool,
}

pub type SeedKey = (String, u8, i64, Role, [u8; 2]);
pub type ValidPairs = HashSet<([u8; 2], [u8; 2])>;
pub type MergedSpans = HashMap<(String, u8), Vec<Span>>;

fn decode_motif_2(codes: &[u8], start_1based: i64) -> Option<[u8; 2]> {
    if start_1based < 1 {
        return None;
    }
    let idx = (start_1based - 1) as usize;
    if idx + 2 > codes.len() {
        return None;
    }
    let c0 = codes[idx] as usize;
    let c1 = codes[idx + 1] as usize;
    Some([BASES[c0], BASES[c1]])
}

pub fn scan_motif_in_spans(codes: &[u8], spans: &[Span], b0: u8, b1: u8) -> Vec<i64> {
    let n = codes.len() as i64;
    if n < 2 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for &(s_start, s_end) in spans {
        let lo = (s_start - 1).max(0) as usize;
        let hi = (s_end - 1).min(n - 1).max(0) as usize;
        if lo >= hi {
            continue;
        }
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
    let mut seed_sites: HashSet<SeedKey> = HashSet::new();
    let mut valid_pairs: ValidPairs = HashSet::new();
    let mut spans_by_ss: HashMap<(String, u8), Vec<Span>> = HashMap::new();

    for tr in transcripts {
        let strand = match tr.strand.as_str() {
            "+" => 0u8,
            "-" => 1u8,
            _ => continue,
        };
        let tx = tx_seqs.get(&tr.seqid, strand);
        let cds = if !tr.cds.is_empty() {
            &tr.cds
        } else {
            &tr.exon
        };
        if cds.is_empty() {
            continue;
        }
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
            let left = pair[0].1;
            let right = pair[1].0;
            if left + 1 >= right {
                continue;
            }
            let d_pos = left + 1;
            let a_pos = right - 2;
            if let (Some(d_motif), Some(a_motif)) =
                (decode_motif_2(tx, d_pos), decode_motif_2(tx, a_pos))
            {
                if !d_motif.contains(&b'N') && !a_motif.contains(&b'N') {
                    seed_sites.insert((tr.seqid.clone(), strand, d_pos, Role::Donor, d_motif));
                    seed_sites.insert((tr.seqid.clone(), strand, a_pos, Role::Acceptor, a_motif));
                    valid_pairs.insert((d_motif, a_motif));
                }
            }
        }
    }

    let merged_by_ss: MergedSpans = spans_by_ss
        .into_iter()
        .map(|(k, v)| (k, merge(&v)))
        .collect();
    (seed_sites, valid_pairs, merged_by_ss)
}

fn fit_and_score(
    mat: &SiteFeatures<'_>,
    mu: &[f64],
    inv_sd: &[f64],
    is_seed: &[bool],
) -> (Vec<bool>, Vec<f64>) {
    let n = is_seed.len();
    let n_pos = is_seed.iter().filter(|&&b| b).count();
    let n_neg = n - n_pos;
    if n_pos < 2 || n_neg < 2 {
        return (is_seed.to_vec(), vec![0.0f64; n]);
    }
    let post = fit_and_decision_function(mat, mu, inv_sd, is_seed, n_pos, n_neg);
    let prior_log_odds = (n_pos as f64 / n_neg as f64).ln();
    let mut keep = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n);
    for i in 0..n {
        let sd = is_seed[i];
        let p = post[i];
        keep.push(sd || p > 0.0);
        scores.push(if sd { p - prior_log_odds } else { p });
    }
    (keep, scores)
}

pub fn build_candidates(
    genome: &Genome,
    tx_seqs: &TxSeqs<'_>,
    seed_sites: &HashSet<SeedKey>,
    merged_by_ss: &MergedSpans,
) -> Vec<CandidateSite> {
    let role_motifs: Vec<(Role, [u8; 2])> = seed_sites
        .iter()
        .map(|&(_, _, _, role, motif)| (role, motif))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if role_motifs.is_empty() {
        return Vec::new();
    }

    let mut roles_by_motif: BTreeMap<[u8; 2], Vec<Role>> = BTreeMap::new();
    for &(role, motif) in &role_motifs {
        roles_by_motif.entry(motif).or_default().push(role);
    }

    let kernels = CwtKernels::defaults();
    let d = kernels.site_feat_dim;

    let ss_list: Vec<(&str, u8, &[Span])> = genome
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
        .collect();

    let mut seed_pos_by_group: HashMap<(&str, u8, Role, [u8; 2]), HashSet<i64>> = HashMap::new();
    for (seqid, strand, pos, role, motif) in seed_sites {
        seed_pos_by_group
            .entry((seqid.as_str(), *strand, *role, *motif))
            .or_default()
            .insert(*pos);
    }

    let mut sites: Vec<CandidateSite> = Vec::new();

    for (motif, roles) in roles_by_motif {
        let b0 = LUT[motif[0] as usize];
        let b1 = LUT[motif[1] as usize];

        let scanned: Vec<(&str, u8, Vec<i64>)> = ss_list
            .par_iter()
            .filter_map(|&(seqid, strand, spans)| {
                let tx = tx_seqs.get(seqid, strand);
                let tx_pos = scan_motif_in_spans(tx, spans, b0, b1);
                if tx_pos.is_empty() {
                    None
                } else {
                    Some((seqid, strand, tx_pos))
                }
            })
            .collect();

        let total_n: usize = scanned.iter().map(|(_, _, p)| p.len()).sum();
        if total_n == 0 {
            continue;
        }

        let mut segments: Vec<(&[u8], &[i64], usize)> = Vec::with_capacity(scanned.len());
        let mut offset = 0usize;
        for (seqid, strand, tx_pos) in &scanned {
            segments.push((tx_seqs.get(seqid, *strand), tx_pos.as_slice(), offset));
            offset += tx_pos.len();
        }

        let mut role_seeds: Vec<(Role, Vec<bool>, bool)> = Vec::with_capacity(roles.len());
        for role in roles {
            let mut all_seed = Vec::with_capacity(total_n);
            let mut n_pos = 0usize;
            for (seqid, strand, tx_pos) in &scanned {
                if let Some(pos_set) = seed_pos_by_group.get(&(*seqid, *strand, role, motif)) {
                    for &p in tx_pos {
                        let is_sd = pos_set.contains(&p);
                        if is_sd {
                            n_pos += 1;
                        }
                        all_seed.push(is_sd);
                    }
                } else {
                    all_seed.resize(all_seed.len() + tx_pos.len(), false);
                }
            }
            let fits = n_pos >= 2 && (total_n - n_pos) >= 2;
            role_seeds.push((role, all_seed, fits));
        }

        for (role, all_seed, fits) in role_seeds {
            let pos_offset = match role {
                Role::Donor => 0,
                Role::Acceptor => 1,
            };
            let mat = SiteFeatures {
                segments: &segments,
                kernels: &kernels,
                n_samples: total_n,
                d,
                pos_offset,
            };
            let (mu, inv_sd) = if fits {
                compute_mean_inv_std(&mat)
            } else {
                (Vec::new(), Vec::new())
            };
            let (keep, scores) = fit_and_score(&mat, &mu, &inv_sd, &all_seed);
            let mut row_off = 0usize;
            for (seqid, strand, tx_pos) in &scanned {
                let size = tx_pos.len();
                for idx in 0..size {
                    if keep[row_off + idx] {
                        sites.push(CandidateSite {
                            seqid: (*seqid).to_owned(),
                            strand: *strand,
                            tx_start: tx_pos[idx],
                            role,
                            motif,
                            score: scores[row_off + idx],
                            is_seed: all_seed[row_off + idx],
                        });
                    }
                }
                row_off += size;
            }
        }
    }

    sites.sort_by(|a, b| {
        a.seqid
            .cmp(&b.seqid)
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| a.tx_start.cmp(&b.tx_start))
            .then_with(|| a.role.cmp(&b.role))
    });
    sites
}
