use std::collections::HashMap;
use std::path::Path;

use surfboard::gff3::{Span, Transcript, parse_gff3};
use surfboard::seq::{Genome, read_fasta};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrandFilter {
    Both,
    Plus,
    Minus,
}

#[derive(Clone, Debug)]
pub struct IndexedTranscript {
    pub seqid: String,
    pub strand: char,
    pub gid: String,
    pub tid: String,
    pub start: i64,
    pub end: i64,
    pub prefix_max_end: i64,
    pub exons: Vec<Span>,
    pub cds: Vec<Span>,
    pub utr5: Vec<Span>,
    pub utr3: Vec<Span>,
}

pub struct GenomeData {
    pub genome: Genome,
    pub transcripts_by_seq: HashMap<String, Vec<IndexedTranscript>>,
    pub fasta_label: String,
    pub gff3_label: Option<String>,
}

impl GenomeData {
    pub fn load(fasta_path: &Path, gff3_path: Option<&Path>) -> Result<Self, String> {
        let genome = read_fasta(fasta_path)?;
        let fasta_label = fasta_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("fasta")
            .to_owned();
        let mut data = Self {
            genome,
            transcripts_by_seq: HashMap::new(),
            fasta_label,
            gff3_label: None,
        };
        if let Some(gff) = gff3_path {
            data.load_gff3(gff)?;
        }
        Ok(data)
    }

    pub fn load_gff3(&mut self, gff3_path: &Path) -> Result<(), String> {
        let transcripts = parse_gff3(gff3_path)?;
        self.index_transcripts(transcripts);
        self.gff3_label = Some(
            gff3_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("gff3")
                .to_owned(),
        );
        Ok(())
    }

    fn index_transcripts(&mut self, transcripts: Vec<Transcript>) {
        let mut by_seq: HashMap<String, Vec<IndexedTranscript>> = HashMap::new();
        for tr in transcripts {
            let exons = if !tr.exon.is_empty() {
                tr.exon
            } else {
                tr.cds.clone()
            };
            if exons.is_empty() {
                continue;
            }
            let start = exons.iter().map(|&(a, _)| a).min().unwrap();
            let end = exons.iter().map(|&(_, b)| b).max().unwrap();
            let strand = tr.strand.chars().next().unwrap_or('.');
            by_seq
                .entry(tr.seqid.clone())
                .or_default()
                .push(IndexedTranscript {
                    seqid: tr.seqid,
                    strand,
                    gid: tr.gid,
                    tid: tr.tid,
                    start,
                    end,
                    prefix_max_end: end,
                    exons,
                    cds: tr.cds,
                    utr5: tr.utr5,
                    utr3: tr.utr3,
                });
        }

        for list in by_seq.values_mut() {
            list.sort_by(|a, b| {
                a.start
                    .cmp(&b.start)
                    .then_with(|| b.end.cmp(&a.end))
                    .then_with(|| a.tid.cmp(&b.tid))
            });
            let mut running_max = i64::MIN;
            for item in list.iter_mut() {
                if item.end > running_max {
                    running_max = item.end;
                }
                item.prefix_max_end = running_max;
            }
        }

        self.transcripts_by_seq = by_seq;
    }

    pub fn seq_len(&self, seqid: &str) -> i64 {
        self.genome.get(seqid).map(|s| s.len() as i64).unwrap_or(0)
    }

    pub fn query_range<'a>(
        &'a self,
        seqid: &str,
        start: i64,
        end: i64,
        strand_filter: StrandFilter,
    ) -> Vec<&'a IndexedTranscript> {
        let Some(list) = self.transcripts_by_seq.get(seqid) else {
            return Vec::new();
        };
        if list.is_empty() || start > end {
            return Vec::new();
        }
        let upper = list.partition_point(|t| t.start <= end);
        let mut hits = Vec::new();
        let mut i = upper;
        while i > 0 {
            i -= 1;
            let item = &list[i];
            if item.prefix_max_end < start {
                break;
            }
            if item.end >= start {
                let strand_ok = match strand_filter {
                    StrandFilter::Both => true,
                    StrandFilter::Plus => item.strand == '+',
                    StrandFilter::Minus => item.strand == '-',
                };
                if strand_ok {
                    hits.push(item);
                }
            }
        }
        hits.reverse();
        hits
    }

    pub fn next_transcript(&self, seqid: &str, pos: i64) -> Option<&IndexedTranscript> {
        let list = self.transcripts_by_seq.get(seqid)?;
        let idx = list.partition_point(|t| t.start <= pos);
        list.get(idx)
    }

    pub fn prev_transcript(&self, seqid: &str, pos: i64) -> Option<&IndexedTranscript> {
        let list = self.transcripts_by_seq.get(seqid)?;
        let idx = list.partition_point(|t| t.start < pos);
        if idx > 0 { list.get(idx - 1) } else { None }
    }

    pub fn resolve_locus_or_gene(
        &self,
        query: &str,
        current_seqid: &str,
    ) -> Option<(String, f64, f64)> {
        let q = query.trim();
        if q.is_empty() {
            return None;
        }

        let (target_seq, coord_part) = if let Some((left, right)) = q.split_once(':') {
            let seq = left.trim();
            if self.genome.contains(seq) {
                (seq.to_owned(), right.trim())
            } else {
                return self.search_gene_id(q);
            }
        } else {
            (current_seqid.to_owned(), q)
        };

        let cleaned: String = coord_part.chars().filter(|&c| c != ',').collect();
        if let Some((s_str, e_str)) = cleaned.split_once('-') {
            if let (Ok(s), Ok(e)) = (parse_bp(s_str), parse_bp(e_str)) {
                let (lo, hi) = if s <= e { (s, e) } else { (e, s) };
                return Some((target_seq, lo.max(1.0), hi.max(lo + 10.0)));
            }
        } else if let Ok(pos) = parse_bp(&cleaned) {
            return Some((target_seq, (pos - 500.0).max(1.0), pos + 500.0));
        }

        self.search_gene_id(q)
    }

    fn search_gene_id(&self, query: &str) -> Option<(String, f64, f64)> {
        let q_lower = query.to_ascii_lowercase();
        let mut best: Option<&IndexedTranscript> = None;

        for seqid in &self.genome.order {
            if let Some(list) = self.transcripts_by_seq.get(seqid) {
                for tr in list {
                    if tr.tid.eq_ignore_ascii_case(query) || tr.gid.eq_ignore_ascii_case(query) {
                        let span = (tr.end - tr.start + 1).max(100) as f64;
                        let pad = (span * 0.15).max(100.0);
                        return Some((
                            tr.seqid.clone(),
                            (tr.start as f64 - pad).max(1.0),
                            tr.end as f64 + pad,
                        ));
                    }
                    if best.is_none()
                        && (tr.tid.to_ascii_lowercase().contains(&q_lower)
                            || tr.gid.to_ascii_lowercase().contains(&q_lower))
                    {
                        best = Some(tr);
                    }
                }
            }
        }

        best.map(|tr| {
            let span = (tr.end - tr.start + 1).max(100) as f64;
            let pad = (span * 0.15).max(100.0);
            (
                tr.seqid.clone(),
                (tr.start as f64 - pad).max(1.0),
                tr.end as f64 + pad,
            )
        })
    }
}

fn parse_bp(s: &str) -> Result<f64, ()> {
    let s = s.trim().to_ascii_lowercase();
    if let Some(v) = s.strip_suffix("mb") {
        v.trim().parse::<f64>().map(|x| x * 1e6).map_err(|_| ())
    } else if let Some(v) = s.strip_suffix("kb") {
        v.trim().parse::<f64>().map(|x| x * 1e3).map_err(|_| ())
    } else if let Some(v) = s.strip_suffix("bp") {
        v.trim().parse::<f64>().map_err(|_| ())
    } else {
        s.parse::<f64>().map_err(|_| ())
    }
}

pub fn pack_lanes<'a>(
    transcripts: &[&'a IndexedTranscript],
    min_gap_bp: i64,
) -> (Vec<(&'a IndexedTranscript, usize)>, usize) {
    let mut lane_ends: Vec<i64> = Vec::new();
    let mut placed = Vec::with_capacity(transcripts.len());

    for &tr in transcripts {
        let mut chosen = None;
        for (lane_idx, lane_end) in lane_ends.iter_mut().enumerate() {
            if tr.start > *lane_end + min_gap_bp {
                *lane_end = tr.end;
                chosen = Some(lane_idx);
                break;
            }
        }
        let lane = match chosen {
            Some(l) => l,
            None => {
                lane_ends.push(tr.end);
                lane_ends.len() - 1
            }
        };
        placed.push((tr, lane));
    }

    (placed, lane_ends.len())
}
