use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use rayon::prelude::*;

use crate::io::TextReader;

pub const NUM_MOTIF2: usize = 16;
pub type Genome = HashMap<String, Vec<u8>>;

#[inline]
pub fn base_code(b: u8) -> u8 {
    match b | 32 {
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
    pub fn parse(s: &str) -> Option<Self> {
        match s {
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
    pub fn at(tx: &[u8], pos_1b: i64) -> Option<Self> {
        let i = usize::try_from(pos_1b - 1).ok()?;
        let p = tx.get(i..i + 2)?;
        Self::from_codes(p[0], p[1])
    }

    #[inline]
    pub fn from_codes(b0: u8, b1: u8) -> Option<Self> {
        (b0 < 4 && b1 < 4).then_some(Self((b0 << 2) | b1))
    }

    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

pub struct TxSeqs<'a> {
    fwd: &'a Genome,
    rev: HashMap<&'a str, Vec<u8>>,
}

impl<'a> TxSeqs<'a> {
    pub fn new(genome: &'a Genome) -> Self {
        let rev = genome
            .par_iter()
            .map(|(k, v)| (k.as_str(), revcomp(v)))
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

pub fn read_fasta_from<R: BufRead + ?Sized>(r: &mut R, src: &str) -> Result<Genome, String> {
    let (mut seqs, mut name, mut bases) = (Genome::new(), None::<String>, Vec::new());
    let flush = |nm: &mut Option<String>, bs: &mut Vec<u8>, map: &mut Genome| {
        let id = nm.take().unwrap();
        if bs.is_empty() {
            return Err(format!("{src}: empty FASTA record '{id}'"));
        }
        map.insert(id, std::mem::take(bs));
        Ok(())
    };
    let (mut line, mut lno) = (String::new(), 0usize);
    while r.read_line(&mut line).map_err(|e| format!("{src}: {e}"))? > 0 {
        lno += 1;
        let t = line.trim();
        if let Some(rest) = t.strip_prefix('>') {
            if name.is_some() {
                flush(&mut name, &mut bases, &mut seqs)?;
            }
            match rest.split_whitespace().next() {
                Some(id) if !seqs.contains_key(id) => name = Some(id.to_owned()),
                _ => return Err(format!("{src}:{lno}: missing or duplicate FASTA ID")),
            }
        } else if !t.is_empty() {
            if name.is_none() {
                return Err(format!("{src}:{lno}: expected a FASTA header"));
            }
            bases.extend(
                t.bytes()
                    .filter(|b| !b.is_ascii_whitespace())
                    .map(base_code),
            );
        }
        line.clear();
    }
    if name.is_none() {
        return Err(format!("{src}: no FASTA records"));
    }
    flush(&mut name, &mut bases, &mut seqs)?;
    Ok(seqs)
}

pub fn read_fasta(path: &Path) -> Result<Genome, String> {
    let label = path.display().to_string();
    let mut r = TextReader::open(path).map_err(|e| format!("{label}: {e}"))?;
    let g = read_fasta_from(r.reader(), &label)?;
    r.finish().map_err(|e| format!("{label}: {e}"))?;
    Ok(g)
}

pub fn revcomp(codes: &[u8]) -> Vec<u8> {
    const COMP: [u8; 5] = [3, 2, 1, 0, 4];
    codes.iter().rev().map(|&c| COMP[c as usize]).collect()
}

#[inline]
pub fn orient_interval(a: i64, b: i64, strand: Strand, len: i64) -> (i64, i64) {
    if strand == Strand::Plus {
        (a, b)
    } else {
        (len - b + 1, len - a + 1)
    }
}
