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

#[inline]
pub fn complement_code(code: u8) -> u8 {
    COMP[usize::from(code.min(4))]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Strand {
    Plus = 0,
    Minus = 1,
}

impl Strand {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Plus => "+",
            Self::Minus => "-",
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

    #[inline]
    pub fn get(&self, idx: usize) -> u8 {
        let b = self.data[idx >> 1];
        if idx.is_multiple_of(2) {
            b & 0x0f
        } else {
            b >> 4
        }
    }

    pub fn unpack_range(&self, start: usize, end: usize, dst: &mut Vec<u8>) {
        dst.clear();
        let lo = start.min(self.len);
        let hi = end.min(self.len);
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
        let mut byte_idx = idx >> 1;
        let end_byte = pair_end >> 1;
        while byte_idx < end_byte {
            let b = self.data[byte_idx];
            dst.push(b & 0x0f);
            dst.push(b >> 4);
            byte_idx += 1;
        }
        if pair_end < hi {
            dst.push(self.data[byte_idx] & 0x0f);
        }
    }

    pub fn unpack_revcomp_range(&self, start: usize, end: usize, dst: &mut Vec<u8>) {
        dst.clear();
        let lo = start.min(self.len);
        let hi = end.min(self.len);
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
        let mut byte_idx = idx >> 1;
        let lo_byte = pair_lo >> 1;
        while byte_idx > lo_byte {
            byte_idx -= 1;
            let b = self.data[byte_idx];
            dst.push(complement_code(b >> 4));
            dst.push(complement_code(b & 0x0f));
        }
        if lo < pair_lo {
            dst.push(complement_code(self.data[lo >> 1] >> 4));
        }
    }

    #[inline]
    pub fn site_window_code(
        &self,
        site_pos: usize,
        center: usize,
        win_idx: usize,
        strand: Strand,
    ) -> u8 {
        let rel = win_idx as isize - center as isize;
        let idx = match strand {
            Strand::Plus => site_pos as isize + rel,
            Strand::Minus => site_pos as isize + 1 - rel,
        };
        if idx < 0 || (idx as usize) >= self.len {
            return 4;
        }
        let code = self.get(idx as usize);
        match strand {
            Strand::Plus => code,
            Strand::Minus => complement_code(code),
        }
    }

    pub fn shrink_to_fit(&mut self) {
        self.data.shrink_to_fit();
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
    TextReader::with_reader(path, |r, label| read_fasta_from(r, label))
}
