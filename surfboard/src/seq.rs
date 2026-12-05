use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};

pub const LUT: [u8; 256] = {
    let mut table = [4u8; 256];
    table[b'A' as usize] = 0;
    table[b'C' as usize] = 1;
    table[b'G' as usize] = 2;
    table[b'T' as usize] = 3;
    table[b'a' as usize] = 0;
    table[b'c' as usize] = 1;
    table[b'g' as usize] = 2;
    table[b't' as usize] = 3;
    table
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
        self.seqs.get(seqid).map(|v| v.as_slice())
    }

    pub fn contains(&self, seqid: &str) -> bool {
        self.seqs.contains_key(seqid)
    }

    pub fn sequence_regions(&self) -> Vec<(String, usize)> {
        self.order
            .iter()
            .map(|seqid| (seqid.clone(), self.seqs[seqid].len()))
            .collect()
    }
}

pub struct TxSeqs<'a> {
    genome: &'a Genome,
    rev_seqs: HashMap<String, Vec<u8>>,
}

impl<'a> TxSeqs<'a> {
    pub fn new(genome: &'a Genome) -> Self {
        let mut rev_seqs = HashMap::with_capacity(genome.order.len());
        for seqid in &genome.order {
            rev_seqs.insert(seqid.clone(), revcomp(&genome.seqs[seqid]));
        }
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
        let is_gz = path.to_str().map(|s| s.ends_with(".gz")).unwrap_or(false);
        if is_gz {
            let mut child = Command::new("gzip")
                .arg("-dc")
                .arg(path)
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .map_err(|e| {
                    io::Error::new(
                        e.kind(),
                        format!("failed to launch gzip for {}: {e}", path.display()),
                    )
                })?;
            let stdout = child.stdout.take().ok_or_else(|| {
                io::Error::new(io::ErrorKind::Other, "failed to capture gzip stdout")
            })?;
            Ok(Self {
                inner: Box::new(BufReader::with_capacity(1 << 20, stdout)),
                child: Some(child),
            })
        } else {
            let file = File::open(path)?;
            Ok(Self {
                inner: Box::new(BufReader::with_capacity(1 << 20, file)),
                child: None,
            })
        }
    }

    pub fn read_line(&mut self, buf: &mut String) -> io::Result<usize> {
        self.inner.read_line(buf)
    }

    pub fn finish(mut self) -> io::Result<()> {
        drop(self.inner);
        if let Some(mut child) = self.child.take() {
            let status = child.wait()?;
            if !status.success() {
                return Err(io::Error::new(
                    io::ErrorKind::Other,
                    format!("gzip decompression failed with status {status}"),
                ));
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
        let is_gz = path.to_str().map(|s| s.ends_with(".gz")).unwrap_or(false);
        let file = File::create(path)?;
        if is_gz {
            let mut child = Command::new("gzip")
                .arg("-c")
                .stdin(Stdio::piped())
                .stdout(Stdio::from(file))
                .stderr(Stdio::inherit())
                .spawn()
                .map_err(|e| {
                    io::Error::new(
                        e.kind(),
                        format!("failed to launch gzip for {}: {e}", path.display()),
                    )
                })?;
            let stdin = child.stdin.take().ok_or_else(|| {
                io::Error::new(io::ErrorKind::Other, "failed to capture gzip stdin")
            })?;
            Ok(Self {
                inner: Some(Box::new(BufWriter::with_capacity(1 << 20, stdin))),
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
        if let Some(mut child) = self.child.take() {
            let status = child.wait()?;
            if !status.success() {
                return Err(io::Error::new(
                    io::ErrorKind::Other,
                    format!("gzip compression failed with status {status}"),
                ));
            }
        }
        Ok(())
    }
}

pub fn read_fasta(path: &Path) -> Result<Genome, String> {
    let mut reader = TextReader::open(path)
        .map_err(|e| format!("{}: failed to open FASTA: {e}", path.display()))?;
    let mut order: Vec<String> = Vec::new();
    let mut seqs: HashMap<String, Vec<u8>> = HashMap::new();
    let mut name: Option<String> = None;
    let mut bases: Vec<u8> = Vec::new();

    let finish_record = |name: &mut Option<String>,
                         bases: &mut Vec<u8>,
                         order: &mut Vec<String>,
                         seqs: &mut HashMap<String, Vec<u8>>|
     -> Result<(), String> {
        let seq_name = name.take().unwrap();
        if bases.is_empty() {
            return Err(format!(
                "{}: empty FASTA record '{}'",
                path.display(),
                seq_name
            ));
        }
        order.push(seq_name.clone());
        seqs.insert(seq_name, std::mem::take(bases));
        Ok(())
    };

    let mut line = String::new();
    let mut line_number: usize = 0;
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("{}: read error: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        line_number += 1;
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix('>') {
            if name.is_some() {
                finish_record(&mut name, &mut bases, &mut order, &mut seqs)?;
            }
            let header_id = rest.split_whitespace().next();
            match header_id {
                None => {
                    return Err(format!(
                        "{}:{}: missing or duplicate FASTA ID",
                        path.display(),
                        line_number
                    ));
                }
                Some(id) if seqs.contains_key(id) => {
                    return Err(format!(
                        "{}:{}: missing or duplicate FASTA ID",
                        path.display(),
                        line_number
                    ));
                }
                Some(id) => {
                    name = Some(id.to_owned());
                }
            }
        } else if !trimmed.is_empty() {
            if name.is_none() {
                return Err(format!(
                    "{}:{}: expected a FASTA header",
                    path.display(),
                    line_number
                ));
            }
            if trimmed.is_ascii() {
                bases.reserve(trimmed.len());
                for &b in trimmed.as_bytes() {
                    if !b.is_ascii_whitespace() {
                        bases.push(LUT[b as usize]);
                    }
                }
            } else {
                for ch in trimmed.chars() {
                    if !ch.is_whitespace() {
                        if ch.is_ascii() {
                            bases.push(LUT[ch as usize]);
                        } else {
                            bases.push(4);
                        }
                    }
                }
            }
        }
    }
    reader
        .finish()
        .map_err(|e| format!("{}: reader error: {e}", path.display()))?;

    if name.is_none() {
        return Err(format!("{}: no FASTA records", path.display()));
    }
    finish_record(&mut name, &mut bases, &mut order, &mut seqs)?;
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
