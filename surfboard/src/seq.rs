use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};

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

#[inline]
pub fn is_stop_codon(b0: u8, b1: u8, b2: u8) -> bool {
    matches!((b0, b1, b2), (3, 0, 0) | (3, 0, 2) | (3, 2, 0))
}

pub struct Genome {
    pub order: Vec<String>,
    pub seqs: HashMap<String, Vec<u8>>,
}

impl Genome {
    pub fn get(&self, seqid: &str) -> Option<&[u8]> {
        self.seqs.get(seqid).map(Vec::as_slice)
    }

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
            .iter()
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
}

pub struct TextReader {
    inner: Box<dyn BufRead>,
    child: Option<Child>,
}

impl TextReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        if path.to_str().is_some_and(|s| s.ends_with(".gz")) {
            let mut child = Command::new("gzip")
                .arg("-dc")
                .arg(path)
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()?;
            let out = child
                .stdout
                .take()
                .ok_or_else(|| io::Error::other("failed to capture gzip stdout"))?;
            Ok(Self {
                inner: Box::new(BufReader::with_capacity(1 << 20, out)),
                child: Some(child),
            })
        } else {
            Ok(Self {
                inner: Box::new(BufReader::with_capacity(1 << 20, File::open(path)?)),
                child: None,
            })
        }
    }

    pub fn read_line(&mut self, buf: &mut String) -> io::Result<usize> {
        self.inner.read_line(buf)
    }

    pub fn finish(mut self) -> io::Result<()> {
        drop(self.inner);
        if let Some(mut c) = self.child.take() {
            let st = c.wait()?;
            if !st.success() {
                return Err(io::Error::other(format!("gzip decompression failed: {st}")));
            }
        }
        Ok(())
    }
}

pub struct TextWriter {
    inner: Option<Box<dyn Write>>,
    child: Option<Child>,
}

impl TextWriter {
    pub fn create(path: &Path) -> io::Result<Self> {
        let file = File::create(path)?;
        if path.to_str().is_some_and(|s| s.ends_with(".gz")) {
            let mut child = Command::new("gzip")
                .arg("-c")
                .stdin(Stdio::piped())
                .stdout(Stdio::from(file))
                .stderr(Stdio::inherit())
                .spawn()?;
            let inp = child
                .stdin
                .take()
                .ok_or_else(|| io::Error::other("failed to capture gzip stdin"))?;
            Ok(Self {
                inner: Some(Box::new(BufWriter::with_capacity(1 << 20, inp))),
                child: Some(child),
            })
        } else {
            Ok(Self {
                inner: Some(Box::new(BufWriter::with_capacity(1 << 20, file))),
                child: None,
            })
        }
    }

    pub fn writer(&mut self) -> &mut dyn Write {
        self.inner.as_deref_mut().expect("writer already finished")
    }

    pub fn finish(mut self) -> io::Result<()> {
        if let Some(mut w) = self.inner.take() {
            w.flush()?;
        }
        if let Some(mut c) = self.child.take() {
            let st = c.wait()?;
            if !st.success() {
                return Err(io::Error::other(format!("gzip compression failed: {st}")));
            }
        }
        Ok(())
    }
}

pub fn read_fasta(path: &Path) -> Result<Genome, String> {
    let mut reader = TextReader::open(path)
        .map_err(|e| format!("{}: failed to open FASTA: {e}", path.display()))?;
    let (mut order, mut seqs) = (Vec::new(), HashMap::new());
    let (mut name, mut bases) = (None::<String>, Vec::new());

    let flush = |nm: &mut Option<String>,
                 bs: &mut Vec<u8>,
                 ord: &mut Vec<String>,
                 map: &mut HashMap<String, Vec<u8>>|
     -> Result<(), String> {
        let id = nm.take().unwrap();
        if bs.is_empty() {
            return Err(format!("{}: empty FASTA record '{id}'", path.display()));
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
            .map_err(|e| format!("{}: read error: {e}", path.display()))?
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
                _ => {
                    return Err(format!(
                        "{}:{lno}: missing or duplicate FASTA ID",
                        path.display()
                    ));
                }
            }
        } else if !t.is_empty() {
            if name.is_none() {
                return Err(format!("{}:{lno}: expected a FASTA header", path.display()));
            }
            bases.extend(
                t.bytes()
                    .filter(|b| !b.is_ascii_whitespace())
                    .map(|b| LUT[b as usize]),
            );
        }
    }
    reader
        .finish()
        .map_err(|e| format!("{}: reader error: {e}", path.display()))?;
    if name.is_none() {
        return Err(format!("{}: no FASTA records", path.display()));
    }
    flush(&mut name, &mut bases, &mut order, &mut seqs)?;
    Ok(Genome { order, seqs })
}

pub fn revcomp(codes: &[u8]) -> Vec<u8> {
    codes
        .iter()
        .rev()
        .map(|&c| COMPLEMENT[c as usize])
        .collect()
}

pub fn build_tx_seqs(genome: &Genome) -> TxSeqs<'_> {
    TxSeqs::new(genome)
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
