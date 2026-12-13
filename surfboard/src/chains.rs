use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::gff3::{Span, Transcript, merge};
use crate::seq::{TxSeqs, is_stop_codon, to_genomic_interval, to_tx_interval};
use crate::sites::{CandidateSite, Role, ValidPairs};

pub fn valid_orf(tx_spans: &[Span], tx: &[u8]) -> bool {
    let mut total_len: usize = 0;
    for &(a, b) in tx_spans {
        if a < 1 || b < a {
            continue;
        }
        let start = (a - 1) as usize;
        let end = (b as usize).min(tx.len());
        if start < end {
            total_len += end - start;
        }
    }
    if total_len < 6 || !total_len.is_multiple_of(3) {
        return false;
    }

    let check_limit = total_len - 3;
    let mut codon = [0u8; 3];
    let mut pos_in_codon = 0usize;
    let mut emitted = 0usize;

    'outer: for &(a, b) in tx_spans {
        if a < 1 || b < a {
            continue;
        }
        let start = (a - 1) as usize;
        let end = (b as usize).min(tx.len());
        if start >= end {
            continue;
        }
        for &base in &tx[start..end] {
            codon[pos_in_codon] = base;
            pos_in_codon += 1;
            emitted += 1;
            if pos_in_codon == 3 {
                if is_stop_codon(codon[0], codon[1], codon[2]) {
                    return false;
                }
                pos_in_codon = 0;
                if emitted >= check_limit {
                    break 'outer;
                }
            }
        }
    }
    true
}

pub fn correct_transcripts(
    transcripts: &[Transcript],
    candidates: &[CandidateSite],
    valid_pairs: &ValidPairs,
    tx_seqs: &TxSeqs<'_>,
) -> Vec<Transcript> {
    let mut donors_by_ss: HashMap<(&str, u8), Vec<&CandidateSite>> = HashMap::new();
    let mut accs_by_ss: HashMap<(&str, u8), Vec<&CandidateSite>> = HashMap::new();
    let mut seed_score: HashMap<(&str, u8, i64, Role), f64> = HashMap::new();

    for site in candidates {
        let key = (site.seqid.as_str(), site.strand);
        match site.role {
            Role::Donor => donors_by_ss.entry(key).or_default().push(site),
            Role::Acceptor => accs_by_ss.entry(key).or_default().push(site),
        }
        if site.is_seed {
            seed_score.insert(
                (site.seqid.as_str(), site.strand, site.tx_start, site.role),
                site.score,
            );
        }
    }

    let kept: Vec<Transcript> = transcripts
        .par_iter()
        .filter_map(|tr| {
            if tr.cds.len() < 2 {
                return Some(tr.clone());
            }
            let strand = match tr.strand.as_str() {
                "+" => 0u8,
                "-" => 1u8,
                _ => return Some(tr.clone()),
            };
            let tx = tx_seqs.get(&tr.seqid, strand);
            let seq_len = tx.len() as i64;
            let mut spans: Vec<Span> = tr
                .cds
                .iter()
                .map(|&(a, b)| to_tx_interval(a, b - a + 1, strand, seq_len))
                .collect();
            spans.sort_unstable();

            let key = (tr.seqid.as_str(), strand);
            let d_list = donors_by_ss.get(&key);
            let a_list = accs_by_ss.get(&key);
            let mut modified = false;
            let mut intron_score_sum = 0.0f64;

            for idx in 0..(spans.len() - 1) {
                let (a1, b1) = spans[idx];
                let (a2, b2) = spans[idx + 1];
                let d_sc = seed_score
                    .get(&(tr.seqid.as_str(), strand, b1 + 1, Role::Donor))
                    .copied()
                    .unwrap_or(0.0);
                let a_sc = seed_score
                    .get(&(tr.seqid.as_str(), strand, a2 - 2, Role::Acceptor))
                    .copied()
                    .unwrap_or(0.0);
                let mut best_sc = d_sc + a_sc;

                if (d_sc <= 0.0 || a_sc <= 0.0)
                    && let (Some(d_sites), Some(a_sites)) = (d_list, a_list)
                {
                    let d0 = d_sites.partition_point(|s| s.tx_start < a1 + 1);
                    let d1 = d_sites.partition_point(|s| s.tx_start <= b2 - 2);
                    let a0 = a_sites.partition_point(|s| s.tx_start < a1 + 2);
                    let a1_i = a_sites.partition_point(|s| s.tx_start <= b2 - 2);
                    let mut best_pair: Option<(i64, i64)> = None;

                    for &d in &d_sites[d0..d1] {
                        if d.score <= 0.0 {
                            continue;
                        }
                        let nb1 = d.tx_start - 1;
                        for &a in &a_sites[a0..a1_i] {
                            if a.score <= 0.0 {
                                continue;
                            }
                            let na2 = a.tx_start + 2;
                            if a.tx_start <= d.tx_start + 1
                                || !valid_pairs.contains(&(d.motif, a.motif))
                                || ((nb1 - b1) - (na2 - a2)) % 3 != 0
                            {
                                continue;
                            }
                            let sc = d.score + a.score;
                            if sc <= best_sc {
                                continue;
                            }
                            let orig_idx = spans[idx];
                            let orig_next = spans[idx + 1];
                            spans[idx] = (a1, nb1);
                            spans[idx + 1] = (na2, b2);
                            let ok = valid_orf(&spans, tx);
                            spans[idx] = orig_idx;
                            spans[idx + 1] = orig_next;
                            if ok {
                                best_sc = sc;
                                best_pair = Some((nb1, na2));
                            }
                        }
                    }

                    if let Some((nb1, na2)) = best_pair {
                        spans[idx] = (a1, nb1);
                        spans[idx + 1] = (na2, b2);
                        modified = true;
                    }
                }
                intron_score_sum += best_sc;
            }

            if intron_score_sum <= 0.0 {
                return None;
            }
            if !modified {
                return Some(tr.clone());
            }

            let mut cds_g: Vec<Span> = spans
                .iter()
                .map(|&(a, b)| to_genomic_interval(a, b, strand, seq_len))
                .collect();
            cds_g.sort_unstable();
            let mut exon_parts = Vec::with_capacity(cds_g.len() + tr.utr5.len() + tr.utr3.len());
            exon_parts.extend_from_slice(&cds_g);
            exon_parts.extend_from_slice(&tr.utr5);
            exon_parts.extend_from_slice(&tr.utr3);

            Some(Transcript {
                seqid: tr.seqid.clone(),
                strand: tr.strand.clone(),
                gid: tr.gid.clone(),
                tid: tr.tid.clone(),
                exon: merge(&exon_parts),
                cds: cds_g,
                utr5: tr.utr5.clone(),
                utr3: tr.utr3.clone(),
                start_codon: Vec::new(),
                stop_codon: Vec::new(),
            })
        })
        .collect();

    if kept.is_empty() {
        transcripts.to_vec()
    } else {
        kept
    }
}

fn build_transcript_from_tx_spans(
    tr: &Transcript,
    tx_spans: &[Span],
    strand: u8,
    seq_len: i64,
    tid: String,
) -> Transcript {
    let mut cds_g: Vec<Span> = tx_spans
        .iter()
        .map(|&(a, b)| to_genomic_interval(a, b, strand, seq_len))
        .collect();
    cds_g.sort_unstable();
    let mut exon_parts = Vec::with_capacity(cds_g.len() + tr.utr5.len() + tr.utr3.len());
    exon_parts.extend_from_slice(&cds_g);
    exon_parts.extend_from_slice(&tr.utr5);
    exon_parts.extend_from_slice(&tr.utr3);
    Transcript {
        seqid: tr.seqid.clone(),
        strand: tr.strand.clone(),
        gid: tr.gid.clone(),
        tid,
        exon: merge(&exon_parts),
        cds: cds_g,
        utr5: tr.utr5.clone(),
        utr3: tr.utr3.clone(),
        start_codon: Vec::new(),
        stop_codon: Vec::new(),
    }
}

pub fn predict_alternative_splicing(
    transcripts: &[Transcript],
    candidates: &[CandidateSite],
    valid_pairs: &ValidPairs,
    tx_seqs: &TxSeqs<'_>,
    min_score: f64,
) -> Vec<Transcript> {
    let mut donors_by_ss: HashMap<(&str, u8), Vec<&CandidateSite>> = HashMap::new();
    let mut accs_by_ss: HashMap<(&str, u8), Vec<&CandidateSite>> = HashMap::new();
    let mut site_by_key: HashMap<(&str, u8, i64, Role), &CandidateSite> = HashMap::new();

    for site in candidates {
        let key = (site.seqid.as_str(), site.strand);
        match site.role {
            Role::Donor => donors_by_ss.entry(key).or_default().push(site),
            Role::Acceptor => accs_by_ss.entry(key).or_default().push(site),
        }
        site_by_key.insert(
            (site.seqid.as_str(), site.strand, site.tx_start, site.role),
            site,
        );
    }

    let per_tr: Vec<Vec<Transcript>> = transcripts
        .par_iter()
        .map(|tr| {
            let mut out = vec![tr.clone()];
            if tr.cds.len() < 2 {
                return out;
            }
            let strand = match tr.strand.as_str() {
                "+" => 0u8,
                "-" => 1u8,
                _ => return out,
            };
            let tx = tx_seqs.get(&tr.seqid, strand);
            let seq_len = tx.len() as i64;
            let mut spans: Vec<Span> = tr
                .cds
                .iter()
                .map(|&(a, b)| to_tx_interval(a, b - a + 1, strand, seq_len))
                .collect();
            spans.sort_unstable();

            let key = (tr.seqid.as_str(), strand);
            let d_list = donors_by_ss.get(&key);
            let a_list = accs_by_ss.get(&key);

            let mut seen: HashSet<Vec<Span>> = HashSet::new();
            seen.insert(spans.clone());
            let mut alts: Vec<(f64, Vec<Span>)> = Vec::new();

            for idx in 0..(spans.len() - 1) {
                let (a1, b1) = spans[idx];
                let (a2, b2) = spans[idx + 1];
                let orig_d = site_by_key.get(&(tr.seqid.as_str(), strand, b1 + 1, Role::Donor));
                let orig_a = site_by_key.get(&(tr.seqid.as_str(), strand, a2 - 2, Role::Acceptor));

                if let (Some(d_sites), Some(a_sites)) = (d_list, a_list) {
                    let d0 = d_sites.partition_point(|s| s.tx_start < a1 + 1);
                    let d1 = d_sites.partition_point(|s| s.tx_start <= b2 - 2);
                    let a0 = a_sites.partition_point(|s| s.tx_start < a1 + 2);
                    let a1_i = a_sites.partition_point(|s| s.tx_start <= b2 - 2);

                    for &d in &d_sites[d0..d1] {
                        let nb1 = d.tx_start - 1;
                        if nb1 < a1 {
                            continue;
                        }
                        let d_changed = nb1 != b1;
                        if d_changed {
                            if d.post <= min_score {
                                continue;
                            }
                        } else if d.score <= 0.0 {
                            continue;
                        }
                        for &a in &a_sites[a0..a1_i] {
                            let na2 = a.tx_start + 2;
                            if na2 > b2 || a.tx_start <= d.tx_start + 1 {
                                continue;
                            }
                            let a_changed = na2 != a2;
                            if !d_changed && !a_changed {
                                continue;
                            }
                            if a_changed {
                                if a.post <= min_score {
                                    continue;
                                }
                            } else if a.score <= 0.0 {
                                continue;
                            }
                            if !valid_pairs.contains(&(d.motif, a.motif))
                                || ((nb1 - b1) - (na2 - a2)) % 3 != 0
                            {
                                continue;
                            }
                            let mut alt_spans = spans.clone();
                            alt_spans[idx] = (a1, nb1);
                            alt_spans[idx + 1] = (na2, b2);
                            if valid_orf(&alt_spans, tx) && seen.insert(alt_spans.clone()) {
                                alts.push((d.post + a.post, alt_spans));
                            }
                        }
                    }

                    if let (Some(od), Some(oa)) = (orig_d, orig_a)
                        && a2 > b1 + 6
                    {
                        let ia0 = a_sites.partition_point(|s| s.tx_start < b1 + 3);
                        let ia1 = a_sites.partition_point(|s| s.tx_start <= a2 - 5);
                        let id0 = d_sites.partition_point(|s| s.tx_start < b1 + 5);
                        let id1 = d_sites.partition_point(|s| s.tx_start <= a2 - 4);

                        for &a_in in &a_sites[ia0..ia1] {
                            if a_in.post <= min_score
                                || !valid_pairs.contains(&(od.motif, a_in.motif))
                            {
                                continue;
                            }
                            let na = a_in.tx_start + 2;
                            for &d_in in &d_sites[id0..id1] {
                                if d_in.post <= min_score
                                    || d_in.tx_start <= a_in.tx_start + 2
                                    || !valid_pairs.contains(&(d_in.motif, oa.motif))
                                {
                                    continue;
                                }
                                let nb = d_in.tx_start - 1;
                                if nb < na || (nb - na + 1) % 3 != 0 {
                                    continue;
                                }
                                let mut alt_spans = Vec::with_capacity(spans.len() + 1);
                                alt_spans.extend_from_slice(&spans[..=idx]);
                                alt_spans.push((na, nb));
                                alt_spans.extend_from_slice(&spans[idx + 1..]);
                                if valid_orf(&alt_spans, tx) && seen.insert(alt_spans.clone()) {
                                    alts.push((a_in.post + d_in.post, alt_spans));
                                }
                            }
                        }
                    }
                }

                if let (Some(od), Some(oa)) = (orig_d, orig_a)
                    && (a2 - b1 - 1) % 3 == 0
                    && od.post <= -min_score
                    && oa.post <= -min_score
                {
                    let mut alt_spans = Vec::with_capacity(spans.len() - 1);
                    alt_spans.extend_from_slice(&spans[..idx]);
                    alt_spans.push((a1, b2));
                    alt_spans.extend_from_slice(&spans[idx + 2..]);
                    if valid_orf(&alt_spans, tx) && seen.insert(alt_spans.clone()) {
                        alts.push((-(od.post + oa.post), alt_spans));
                    }
                }
            }

            for idx in 1..(spans.len() - 1) {
                let (a_mid, b_mid) = spans[idx];
                if (b_mid - a_mid + 1) % 3 != 0 {
                    continue;
                }
                let prev_b = spans[idx - 1].1;
                let next_a = spans[idx + 1].0;
                let d_prev = site_by_key.get(&(tr.seqid.as_str(), strand, prev_b + 1, Role::Donor));
                let a_next =
                    site_by_key.get(&(tr.seqid.as_str(), strand, next_a - 2, Role::Acceptor));
                let a_drop =
                    site_by_key.get(&(tr.seqid.as_str(), strand, a_mid - 2, Role::Acceptor));
                let d_drop = site_by_key.get(&(tr.seqid.as_str(), strand, b_mid + 1, Role::Donor));

                if let (Some(dp), Some(an), Some(ad), Some(dd)) = (d_prev, a_next, a_drop, d_drop)
                    && valid_pairs.contains(&(dp.motif, an.motif))
                    && dp.post > min_score
                    && an.post > min_score
                    && ad.post <= -min_score
                    && dd.post <= -min_score
                {
                    let mut alt_spans = Vec::with_capacity(spans.len() - 1);
                    alt_spans.extend_from_slice(&spans[..idx]);
                    alt_spans.extend_from_slice(&spans[idx + 1..]);
                    if valid_orf(&alt_spans, tx) && seen.insert(alt_spans.clone()) {
                        let sc = (dp.post + an.post) - (ad.post + dd.post);
                        alts.push((sc, alt_spans));
                    }
                }
            }

            alts.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (i, (_, alt_spans)) in alts.into_iter().enumerate() {
                let tid = format!("{}.as{}", tr.tid, i + 1);
                out.push(build_transcript_from_tx_spans(
                    tr, &alt_spans, strand, seq_len, tid,
                ));
            }
            out
        })
        .collect();

    per_tr.into_iter().flatten().collect()
}
