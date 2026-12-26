use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use crate::io::with_reader;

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

#[inline]
pub fn complement_code(code: u8) -> u8 {
    COMP[usize::from(code.min(4))]
}

#[inline]
pub const fn num_site_positions(seq_len: usize) -> usize {
    seq_len.saturating_sub(1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Strand {
    Plus = 0,
    Minus = 1,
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
        let c = code.min(4);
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

    pub fn unpack_range(&self, start: usize, end: usize, dst: &mut Vec<u8>) {
        dst.clear();
        let (lo, hi) = (start.min(self.len), end.min(self.len));
        if lo >= hi {
            return;
        }
        dst.reserve(hi - lo);
        let mut idx = lo;
        if !idx.is_multiple_of(2) {
            dst.push(self.data[idx >> 1] >> 4);
            idx += 1;
        }
        let pair_end = hi & !1;
        for b in &self.data[(idx >> 1)..(pair_end >> 1)] {
            dst.push(b & 0x0f);
            dst.push(b >> 4);
        }
        if pair_end < hi {
            dst.push(self.data[pair_end >> 1] & 0x0f);
        }
    }

    pub fn unpack_revcomp_range(&self, start: usize, end: usize, dst: &mut Vec<u8>) {
        dst.clear();
        let (lo, hi) = (start.min(self.len), end.min(self.len));
        if lo >= hi {
            return;
        }
        dst.reserve(hi - lo);
        let mut idx = hi;
        if !idx.is_multiple_of(2) {
            idx -= 1;
            dst.push(complement_code(self.data[idx >> 1] & 0x0f));
        }
        let pair_lo = (lo + 1) & !1;
        for &b in self.data[(pair_lo >> 1)..(idx >> 1)].iter().rev() {
            dst.push(complement_code(b >> 4));
            dst.push(complement_code(b & 0x0f));
        }
        if lo < pair_lo {
            dst.push(complement_code(self.data[lo >> 1] >> 4));
        }
    }
}

pub fn read_fasta_from<R: BufRead + ?Sized>(
    reader: &mut R,
    source: &str,
) -> Result<Genome, String> {
    let (mut seqs, mut cur, mut bases) = (Genome::new(), None::<String>, PackedSeq::default());
    let flush = |name: &mut Option<String>, b: &mut PackedSeq, m: &mut Genome| {
        let id = name.take().unwrap();
        if b.is_empty() {
            return Err(format!("{source}: empty FASTA record '{id}'"));
        }
        b.data.shrink_to_fit();
        m.insert(id, std::mem::take(b));
        Ok(())
    };
    let (mut line, mut line_no) = (String::new(), 0usize);
    while reader
        .read_line(&mut line)
        .map_err(|e| format!("{source}: {e}"))?
        > 0
    {
        line_no += 1;
        let t = line.trim();
        if let Some(h) = t.strip_prefix('>') {
            if cur.is_some() {
                flush(&mut cur, &mut bases, &mut seqs)?;
            }
            match h.split_whitespace().next() {
                Some(id) if !seqs.contains_key(id) => cur = Some(id.to_owned()),
                _ => return Err(format!("{source}:{line_no}: missing or duplicate FASTA ID")),
            }
        } else if !t.is_empty() {
            if cur.is_none() {
                return Err(format!("{source}:{line_no}: expected FASTA header"));
            }
            for b in t.bytes().filter(|b| !b.is_ascii_whitespace()) {
                bases.push(base_code(b));
            }
        }
        line.clear();
    }
    if cur.is_none() {
        return Err(format!("{source}: no FASTA records"));
    }
    flush(&mut cur, &mut bases, &mut seqs)?;
    Ok(seqs)
}

pub fn read_fasta(path: &Path) -> Result<Genome, String> {
    with_reader(path, |r, label| read_fasta_from(r, label))
}
