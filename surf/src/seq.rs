use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use rayon::prelude::*;

use crate::io::TextReader;

pub const LUT: [u8; 256] = {
    let mut t = [4u8; 256];
    t[b'A' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'T' as usize] = 3;
    t[b'a' as usize] = 0;
    t[b'c' as usize] = 1;
    t[b'g' as usize] = 2;
    t[b't' as usize] = 3;
    t
};

pub const COMPLEMENT: [u8; 5] = [3, 2, 1, 0, 4];
pub const NUM_MOTIF2: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Strand {
    Plus = 0,
    Minus = 1,
}

impl Strand {
    #[inline]
    pub fn parse(symbol: &str) -> Option<Self> {
        match symbol {
            "+" => Some(Self::Plus),
            "-" => Some(Self::Minus),
            _ => None,
        }
    }

    #[inline]
    pub fn code(self) -> u8 {
        self as u8
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Motif2(u8);

impl Motif2 {
    #[inline]
    pub fn at(tx: &[u8], pos_1b: i64) -> Option<Self> {
        let i = usize::try_from(pos_1b - 1).ok()?;
        let pair = tx.get(i..i + 2)?;
        (pair[0] < 4 && pair[1] < 4).then_some(Self((pair[0] << 2) | pair[1]))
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

pub struct Genome {
    pub order: Vec<String>,
    pub seqs: HashMap<String, Vec<u8>>,
}

impl Genome {
    pub fn contains(&self, seqid: &str) -> bool {
        self.seqs.contains_key(seqid)
    }

    pub fn sequence_regions(&self) -> Vec<(String, usize)> {
        self.order
            .iter()
            .map(|id| (id.clone(), self.seqs[id].len()))
            .collect()
    }
}

pub struct TxSeqs<'a> {
    genome: &'a Genome,
    rev_seqs: HashMap<String, Vec<u8>>,
}

impl<'a> TxSeqs<'a> {
    pub fn new(genome: &'a Genome) -> Self {
        let rev_seqs = genome
            .order
            .par_iter()
            .map(|id| (id.clone(), revcomp(&genome.seqs[id])))
            .collect();
        Self { genome, rev_seqs }
    }

    #[inline]
    pub fn get(&self, seqid: &str, strand: u8) -> &[u8] {
        if strand == 0 {
            &self.genome.seqs[seqid]
        } else {
            &self.rev_seqs[seqid]
        }
    }

    #[inline]
    pub fn get_strand(&self, seqid: &str, strand: Strand) -> &[u8] {
        self.get(seqid, strand.code())
    }
}

pub fn read_fasta_from<R: BufRead + ?Sized>(
    reader: &mut R,
    source: &str,
) -> Result<Genome, String> {
    let (mut order, mut seqs) = (Vec::new(), HashMap::new());
    let (mut name, mut bases) = (None::<String>, Vec::new());

    let flush = |nm: &mut Option<String>,
                 bs: &mut Vec<u8>,
                 ord: &mut Vec<String>,
                 map: &mut HashMap<String, Vec<u8>>|
     -> Result<(), String> {
        let id = nm.take().unwrap();
        if bs.is_empty() {
            return Err(format!("{source}: empty FASTA record '{id}'"));
        }
        ord.push(id.clone());
        map.insert(id, std::mem::take(bs));
        Ok(())
    };

    let (mut line, mut lno) = (String::new(), 0usize);
    loop {
        line.clear();
        if reader
            .read_line(&mut line)
            .map_err(|e| format!("{source}: read error: {e}"))?
            == 0
        {
            break;
        }
        lno += 1;
        let t = line.trim();
        if let Some(rest) = t.strip_prefix('>') {
            if name.is_some() {
                flush(&mut name, &mut bases, &mut order, &mut seqs)?;
            }
            match rest.split_whitespace().next() {
                Some(id) if !seqs.contains_key(id) => name = Some(id.to_owned()),
                _ => return Err(format!("{source}:{lno}: missing or duplicate FASTA ID")),
            }
        } else if !t.is_empty() {
            if name.is_none() {
                return Err(format!("{source}:{lno}: expected a FASTA header"));
            }
            bases.extend(
                t.bytes()
                    .filter(|b| !b.is_ascii_whitespace())
                    .map(|b| LUT[b as usize]),
            );
        }
    }
    if name.is_none() {
        return Err(format!("{source}: no FASTA records"));
    }
    flush(&mut name, &mut bases, &mut order, &mut seqs)?;
    Ok(Genome { order, seqs })
}

pub fn read_fasta(path: &Path) -> Result<Genome, String> {
    let label = path.display().to_string();
    let mut reader =
        TextReader::open(path).map_err(|e| format!("{label}: failed to open FASTA: {e}"))?;
    let genome = read_fasta_from(reader.reader(), &label)?;
    reader
        .finish()
        .map_err(|e| format!("{label}: reader error: {e}"))?;
    Ok(genome)
}

pub fn revcomp(codes: &[u8]) -> Vec<u8> {
    codes
        .iter()
        .rev()
        .map(|&c| COMPLEMENT[c as usize])
        .collect()
}

#[inline]
pub fn to_tx_interval(plus_start: i64, length: i64, strand: u8, genome_length: i64) -> (i64, i64) {
    if strand == 0 {
        (plus_start, plus_start + length - 1)
    } else {
        (
            genome_length - plus_start - length + 2,
            genome_length - plus_start + 1,
        )
    }
}

#[inline]
pub fn to_genomic_interval(
    tx_start: i64,
    tx_end: i64,
    strand: u8,
    genome_length: i64,
) -> (i64, i64) {
    if strand == 0 {
        (tx_start, tx_end)
    } else {
        (genome_length - tx_end + 1, genome_length - tx_start + 1)
    }
}
