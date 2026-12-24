use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use crate::io::TextReader;

pub type Genome = HashMap<String, PackedSeq>;

const COMP: [u8; 5] = [3, 2, 1, 0, 4];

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

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackedSeq {
    data: Vec<u8>,
    len: usize,
}

impl PackedSeq {
    pub fn from_codes(codes: &[u8]) -> Self {
        let mut out = Self {
            data: Vec::with_capacity(codes.len().div_ceil(2)),
            len: 0,
        };
        for &c in codes {
            out.push(c);
        }
        out
    }

    #[inline]
    pub fn push(&mut self, code: u8) {
        let c = if code <= 4 { code } else { 4 };
        if self.len.is_multiple_of(2) {
            self.data.push(c);
        } else {
            *self.data.last_mut().unwrap() |= c << 4;
        }
        self.len += 1;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn get(&self, idx: usize) -> u8 {
        let b = self.data[idx >> 1];
        if idx.is_multiple_of(2) {
            b & 0x0f
        } else {
            b >> 4
        }
    }

    pub fn shrink_to_fit(&mut self) {
        self.data.shrink_to_fit();
    }

    pub fn extract_window(
        &self,
        sp0: i64,
        sp1: i64,
        strand: Strand,
        pad: i64,
        buf: &mut Vec<u8>,
    ) -> (i64, i64) {
        let seq_len = self.len as i64;
        let (f0, f1) = orient_interval(sp0, sp1, strand, seq_len);
        let w_lo = (f0 - 1 - pad).max(0) as usize;
        let w_hi = (f1 + pad).min(seq_len) as usize;
        buf.clear();
        buf.reserve(w_hi - w_lo);
        if strand == Strand::Plus {
            for i in w_lo..w_hi {
                buf.push(self.get(i));
            }
            (f0 - w_lo as i64, f1 - w_lo as i64)
        } else {
            for i in (w_lo..w_hi).rev() {
                buf.push(COMP[self.get(i) as usize]);
            }
            let local_s = (w_hi as i64 - f1) + 1;
            (local_s, local_s + (sp1 - sp0))
        }
    }
}

pub fn read_fasta_from<R: BufRead + ?Sized>(
    reader: &mut R,
    source: &str,
) -> Result<Genome, String> {
    let (mut seqs, mut current_id, mut bases) =
        (Genome::new(), None::<String>, PackedSeq::default());
    let flush = |name: &mut Option<String>, seq_bases: &mut PackedSeq, map: &mut Genome| {
        let seqid = name.take().unwrap();
        if seq_bases.is_empty() {
            return Err(format!("{source}: empty FASTA record '{seqid}'"));
        }
        seq_bases.shrink_to_fit();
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
            for b in trimmed.bytes().filter(|b| !b.is_ascii_whitespace()) {
                bases.push(base_code(b));
            }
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
