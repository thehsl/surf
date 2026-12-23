use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use rayon::prelude::*;

use crate::io::TextReader;

pub const NUM_MOTIF2: usize = 16;
pub type Genome = HashMap<String, Vec<u8>>;

#[inline]
pub fn base_code(base: u8) -> u8 {
    match base | 32 {
        b'a' => 0,
        b'c' => 1,
        b'g' => 2,
        b't' => 3,
        _ => 4,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Strand {
    Plus = 0,
    Minus = 1,
}

impl Strand {
    #[inline]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "+" => Some(Self::Plus),
            "-" => Some(Self::Minus),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Motif2(u8);

impl Motif2 {
    #[inline]
    pub fn at(seq: &[u8], pos_1b: i64) -> Option<Self> {
        let idx = usize::try_from(pos_1b - 1).ok()?;
        let pair = seq.get(idx..idx + 2)?;
        Self::from_codes(pair[0], pair[1])
    }

    #[inline]
    pub fn from_codes(base0: u8, base1: u8) -> Option<Self> {
        (base0 < 4 && base1 < 4).then_some(Self((base0 << 2) | base1))
    }

    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

pub struct StrandSeqs<'a> {
    fwd: &'a Genome,
    rev: HashMap<&'a str, Vec<u8>>,
}

impl<'a> StrandSeqs<'a> {
    pub fn new(genome: &'a Genome) -> Self {
        let rev = genome
            .par_iter()
            .map(|(seqid, seq)| (seqid.as_str(), revcomp(seq)))
            .collect();
        Self { fwd: genome, rev }
    }

    #[inline]
    pub fn get_strand(&self, seqid: &str, strand: Strand) -> &[u8] {
        if strand == Strand::Plus {
            &self.fwd[seqid]
        } else {
            &self.rev[seqid]
        }
    }
}

pub fn read_fasta_from<R: BufRead + ?Sized>(
    reader: &mut R,
    source: &str,
) -> Result<Genome, String> {
    let (mut seqs, mut current_id, mut bases) = (Genome::new(), None::<String>, Vec::new());
    let flush = |name: &mut Option<String>, seq_bases: &mut Vec<u8>, map: &mut Genome| {
        let seqid = name.take().unwrap();
        if seq_bases.is_empty() {
            return Err(format!("{source}: empty FASTA record '{seqid}'"));
        }
        map.insert(seqid, std::mem::take(seq_bases));
        Ok(())
    };
    let (mut line, mut line_no) = (String::new(), 0usize);
    while reader
        .read_line(&mut line)
        .map_err(|e| format!("{source}: {e}"))?
        > 0
    {
        line_no += 1;
        let trimmed = line.trim();
        if let Some(header) = trimmed.strip_prefix('>') {
            if current_id.is_some() {
                flush(&mut current_id, &mut bases, &mut seqs)?;
            }
            match header.split_whitespace().next() {
                Some(seqid) if !seqs.contains_key(seqid) => current_id = Some(seqid.to_owned()),
                _ => return Err(format!("{source}:{line_no}: missing or duplicate FASTA ID")),
            }
        } else if !trimmed.is_empty() {
            if current_id.is_none() {
                return Err(format!("{source}:{line_no}: expected a FASTA header"));
            }
            bases.extend(
                trimmed
                    .bytes()
                    .filter(|b| !b.is_ascii_whitespace())
                    .map(base_code),
            );
        }
        line.clear();
    }
    if current_id.is_none() {
        return Err(format!("{source}: no FASTA records"));
    }
    flush(&mut current_id, &mut bases, &mut seqs)?;
    Ok(seqs)
}

pub fn read_fasta(path: &Path) -> Result<Genome, String> {
    let label = path.display().to_string();
    let mut reader = TextReader::open(path).map_err(|e| format!("{label}: {e}"))?;
    let genome = read_fasta_from(reader.reader(), &label)?;
    reader.finish().map_err(|e| format!("{label}: {e}"))?;
    Ok(genome)
}

pub fn revcomp(codes: &[u8]) -> Vec<u8> {
    const COMP: [u8; 5] = [3, 2, 1, 0, 4];
    codes
        .iter()
        .rev()
        .map(|&code| COMP[code as usize])
        .collect()
}

#[inline]
pub fn orient_interval(start: i64, end: i64, strand: Strand, seq_len: i64) -> (i64, i64) {
    if strand == Strand::Plus {
        (start, end)
    } else {
        (seq_len - end + 1, seq_len - start + 1)
    }
}
