use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use rayon::prelude::*;

use crate::gff3::parse_attributes;
use crate::haar::{Complex64, HaarIndex, INDEP_MAPS, MAPPINGS, ORTHO_HAAR_OPS, SITE_FEAT_DIM};
use crate::io::TextReader;
use crate::seq::{Genome, Strand, base_code, read_fasta, revcomp};

pub const HAAR_HALF_WIDTHS: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];

#[derive(Clone)]
pub struct Rng64 {
    state: u64,
}

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() % (bound as u64)) as usize
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

#[inline]
pub fn map_base(code: u8, mapping: usize) -> Complex64 {
    let c = (code as usize).min(4);
    match mapping {
        0 => {
            let z = MAPPINGS[c][2];
            Complex64::new(-z.im, z.re)
        }
        1 => MAPPINGS[c][0],
        2 => {
            let z = MAPPINGS[c][4];
            Complex64::new(z.re, -z.im)
        }
        _ => MAPPINGS[c][mapping % 6],
    }
}

pub fn encode_dna(seq: &str) -> Result<(String, Vec<u8>), String> {
    let clean: String = seq.trim().to_ascii_uppercase();
    if clean.is_empty() {
        return Err("Sequence must be non-empty".into());
    }
    let mut codes = Vec::with_capacity(clean.len());
    for b in clean.bytes() {
        if !matches!(b, b'A' | b'C' | b'G' | b'T' | b'N') {
            return Err(format!("Unsupported nucleotide character: {}", b as char));
        }
        codes.push(base_code(b));
    }
    Ok((clean, codes))
}

pub fn map_signal(seq: &str, mapping: usize) -> Result<(String, Vec<Complex64>), String> {
    let (clean, codes) = encode_dna(seq)?;
    let sig = codes.iter().map(|&c| map_base(c, mapping)).collect();
    Ok((clean, sig))
}

pub fn build_haar_dwt_kernel(half_width: usize, is_approx: bool) -> Vec<Complex64> {
    let h = half_width.max(1) as i64;
    let q = (h / 2).max(1);
    let r = h + q - 1;
    let val = 1.0 / (4.0 * h as f64).sqrt();
    let mut out = Vec::with_capacity((2 * r + 1) as usize);
    for t in -r..=r {
        let re = if is_approx {
            if t >= -h && t < h { val } else { 0.0 }
        } else if t >= -h && t < 0 {
            val
        } else if t >= 0 && t < h {
            -val
        } else {
            0.0
        };
        let im = if is_approx {
            if t >= -h + q && t < h + q { val } else { 0.0 }
        } else if t >= -h + q && t < q {
            val
        } else if t >= q && t < h + q {
            -val
        } else {
            0.0
        };
        out.push(Complex64::new(re, im));
    }
    out
}

pub fn haar_convolve(
    sig: &[Complex64],
    half_width: usize,
    is_approx: bool,
) -> (Vec<Complex64>, Vec<f64>) {
    let kernel = build_haar_dwt_kernel(half_width, is_approx);
    let r = kernel.len() / 2;
    let n = sig.len();
    let mut conv = vec![Complex64::ZERO; n];
    let mut energy = vec![0.0f64; n];
    for i in 0..n {
        let mut re = 0.0;
        let mut im = 0.0;
        for (k_idx, &kv) in kernel.iter().enumerate() {
            let s_idx = (i + r) as isize - k_idx as isize;
            if s_idx >= 0 && (s_idx as usize) < n {
                let sv = sig[s_idx as usize];
                re += sv.re * kv.re - sv.im * kv.im;
                im += sv.re * kv.im + sv.im * kv.re;
            }
        }
        conv[i] = Complex64::new(re, im);
        energy[i] = re * re + im * im;
    }
    (conv, energy)
}

pub struct ComplexPrefix {
    re: Vec<f64>,
    im: Vec<f64>,
}

impl ComplexPrefix {
    pub fn from_codes(codes: &[u8], mapper: impl Fn(u8) -> Complex64) -> Self {
        let n = codes.len();
        let mut re = Vec::with_capacity(n + 1);
        let mut im = Vec::with_capacity(n + 1);
        let (mut acc_re, mut acc_im) = (0.0, 0.0);
        re.push(0.0);
        im.push(0.0);
        for &c in codes {
            let z = mapper(c);
            acc_re += z.re;
            acc_im += z.im;
            re.push(acc_re);
            im.push(acc_im);
        }
        Self { re, im }
    }

    #[inline]
    fn range_sum(&self, lo: i64, hi: i64) -> Complex64 {
        let n = (self.re.len() - 1) as i64;
        let s = lo.clamp(0, n) as usize;
        let e = hi.clamp(0, n) as usize;
        if e <= s {
            return Complex64::ZERO;
        }
        Complex64::new(self.re[e] - self.re[s], self.im[e] - self.im[s])
    }

    #[inline]
    pub fn eval_dwt_at(&self, pos: i64, half_width: usize, is_approx: bool) -> Complex64 {
        let h = half_width.max(1) as i64;
        let q = (h / 2).max(1);
        let val = 1.0 / (4.0 * h as f64).sqrt();
        let (c_re, c_im) = if is_approx {
            (
                self.range_sum(pos - h, pos + h),
                self.range_sum(pos - h + q, pos + h + q),
            )
        } else {
            let a_l = self.range_sum(pos - h, pos);
            let a_r = self.range_sum(pos, pos + h);
            let b_l = self.range_sum(pos - h + q, pos + q);
            let b_r = self.range_sum(pos + q, pos + h + q);
            (
                Complex64::new(a_l.re - a_r.re, a_l.im - a_r.im),
                Complex64::new(b_l.re - b_r.re, b_l.im - b_r.im),
            )
        };
        Complex64::new((c_re.re - c_im.im) * val, (c_re.im + c_im.re) * val)
    }
}

pub fn haar_dwt_scalogram(
    codes: &[u8],
    half_widths: &[usize],
    is_approx: bool,
    is_phase: bool,
    mapping: usize,
) -> Vec<f32> {
    let n = codes.len();
    let n_w = half_widths.len();
    if n == 0 || n_w == 0 {
        return Vec::new();
    }
    let prefix = ComplexPrefix::from_codes(codes, |c| map_base(c, mapping));
    let mut out = vec![0.0f32; n * n_w];
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;

    for (j, &hw) in half_widths.iter().enumerate() {
        let h = hw.max(1);
        let s = 2 * h;
        let q = (h / 2).max(1);
        let val = 1.0 / (s as f64).sqrt();
        let n_blocks = n.div_ceil(s);
        for blk in 0..n_blocks {
            let base = (blk * s) as i64;
            let (ca, cb) = if is_approx {
                (
                    prefix.range_sum(base, base + s as i64).scale(val),
                    prefix
                        .range_sum(base + q as i64, base + q as i64 + s as i64)
                        .scale(val),
                )
            } else {
                let a0 = prefix.range_sum(base, base + h as i64);
                let a1 = prefix.range_sum(base + h as i64, base + s as i64);
                let b0 = prefix.range_sum(base + q as i64, base + q as i64 + h as i64);
                let b1 = prefix.range_sum(base + q as i64 + h as i64, base + q as i64 + s as i64);
                (
                    Complex64::new(a0.re - a1.re, a0.im - a1.im).scale(val),
                    Complex64::new(b0.re - b1.re, b0.im - b1.im).scale(val),
                )
            };
            let w_re = (ca.re - cb.im) * inv_s2;
            let w_im = (ca.im + cb.re) * inv_s2;
            let energy = w_re * w_re + w_im * w_im;
            let v = if is_phase {
                if energy > 1e-12 {
                    w_im.atan2(w_re) as f32
                } else {
                    f32::NAN
                }
            } else {
                energy as f32
            };
            let start = blk * s;
            let end = (start + s).min(n);
            for pos in start..end {
                out[pos * n_w + j] = v;
            }
        }
    }
    out
}

pub fn ortho_haar_specs() -> (Vec<i64>, Vec<&'static str>) {
    let mut scales = Vec::with_capacity(SITE_FEAT_DIM);
    let mut kernels = Vec::with_capacity(SITE_FEAT_DIM);
    for &(a0, a1, b0, b1, sign) in &ORTHO_HAAR_OPS {
        let h = (a1 - a0 + b1 - b0) / 2;
        let k = if sign > 0.0 { "approx" } else { "detail" };
        for _ in 0..3 {
            scales.push(h);
            kernels.push(k);
        }
    }
    (scales, kernels)
}

#[derive(Clone, Debug)]
pub struct RegionEnergyRow {
    pub is_approx: bool,
    pub period: f64,
    pub genome_mean: f64,
    pub exon_mean: f64,
    pub intron_mean: f64,
    pub ss5_mean: f64,
    pub ss3_mean: f64,
    pub genome_bp: u64,
    pub exon_bp: u64,
    pub intron_bp: u64,
    pub ss5_bp: u64,
    pub ss3_bp: u64,
}

type StrandSpanMap = HashMap<(String, Strand), Vec<(usize, usize)>>;
type TxSpanMap = HashMap<String, (String, Strand, Vec<(usize, usize)>)>;
type SitePoint = (usize, u8, usize);
type StrandJob = ((usize, u8), Vec<(usize, i8)>);

fn parse_gff_exon_intron_intervals(
    gff_path: &Path,
) -> Result<(StrandSpanMap, StrandSpanMap), String> {
    let mut reader =
        TextReader::open(gff_path).map_err(|e| format!("{}: {e}", gff_path.display()))?;
    let mut gene_ids: HashSet<String> = HashSet::new();
    let mut rrna_ids: HashSet<String> = HashSet::new();
    let mut parents_by_id: HashMap<String, Vec<String>> = HashMap::new();
    let mut exon_rows: Vec<(String, usize, usize, Strand, Vec<String>)> = Vec::new();
    let mut line = String::new();

    while reader
        .reader()
        .read_line(&mut line)
        .map_err(|e| format!("{}: {e}", gff_path.display()))?
        > 0
    {
        if line.starts_with('#') {
            if line.trim_end_matches(&['\r', '\n'][..]) == "##FASTA" {
                break;
            }
            line.clear();
            continue;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if !trimmed.is_empty() {
            let cols: Vec<&str> = trimmed.split('\t').collect();
            if cols.len() == 9 {
                let ftype = cols[2];
                let mut ident = String::new();
                let mut parents = Vec::new();
                let mut is_rrna = ftype == "rRNA";
                for field in cols[8].split(';') {
                    if let Some((k, v)) = field.split_once('=') {
                        let k = k.trim();
                        if k == "ID" {
                            ident = v.to_owned();
                        } else if k == "Parent" {
                            parents = v
                                .split(',')
                                .filter(|p| !p.is_empty())
                                .map(str::to_owned)
                                .collect();
                        } else if (matches!(k, "gbkey" | "biotype" | "gene_biotype") && v == "rRNA")
                            || (matches!(k, "product" | "description")
                                && v.ends_with("ribosomal RNA"))
                        {
                            is_rrna = true;
                        }
                    }
                }
                if !ident.is_empty() {
                    parents_by_id.insert(ident.clone(), parents.clone());
                    if ftype == "gene" {
                        gene_ids.insert(ident.clone());
                    }
                    if is_rrna {
                        rrna_ids.insert(ident);
                    }
                }
                if !is_rrna
                    && ftype == "exon"
                    && let (Ok(s), Ok(e), Some(strand)) = (
                        cols[3].parse::<usize>(),
                        cols[4].parse::<usize>(),
                        Strand::parse(cols[6]),
                    )
                    && s >= 1
                    && e >= s
                {
                    exon_rows.push((cols[0].to_owned(), s, e, strand, parents));
                }
            }
        }
        line.clear();
    }
    reader
        .finish()
        .map_err(|e| format!("{}: {e}", gff_path.display()))?;

    let mut anc_cache: HashMap<String, (bool, bool)> = HashMap::new();
    let resolve = |parent: &str, cache: &mut HashMap<String, (bool, bool)>| -> (bool, bool) {
        if let Some(&val) = cache.get(parent) {
            return val;
        }
        let mut seen: HashSet<&str> = HashSet::new();
        let mut pending = vec![parent];
        let mut has_gene = false;
        let mut rrna = false;
        while let Some(cur) = pending.pop() {
            if !seen.insert(cur) {
                continue;
            }
            if rrna_ids.contains(cur) {
                rrna = true;
            }
            if gene_ids.contains(cur) {
                has_gene = true;
            } else if let Some(ps) = parents_by_id.get(cur) {
                for p in ps {
                    pending.push(p.as_str());
                }
            }
        }
        cache.insert(parent.to_owned(), (has_gene, rrna));
        (has_gene, rrna)
    };

    let mut exons_by_cs: StrandSpanMap = HashMap::new();
    let mut tx_exons: TxSpanMap = HashMap::new();
    for (seqid, start, end, strand, parents) in exon_rows {
        let resolved: Vec<(bool, bool)> =
            parents.iter().map(|p| resolve(p, &mut anc_cache)).collect();
        if resolved.iter().any(|&(_, r)| r) {
            continue;
        }
        exons_by_cs
            .entry((seqid.clone(), strand))
            .or_default()
            .push((start - 1, end));
        for (parent, (has_gene, _)) in parents.into_iter().zip(resolved) {
            if has_gene {
                tx_exons
                    .entry(parent)
                    .or_insert_with(|| (seqid.clone(), strand, Vec::new()))
                    .2
                    .push((start - 1, end));
            }
        }
    }

    let mut introns_by_cs: StrandSpanMap = HashMap::new();
    for (seqid, strand, mut spans) in tx_exons.into_values() {
        spans.sort_unstable();
        spans.dedup();
        for pair in spans.windows(2) {
            if pair[1].0 > pair[0].1 {
                introns_by_cs
                    .entry((seqid.clone(), strand))
                    .or_default()
                    .push((pair[0].1, pair[1].0));
            }
        }
    }
    Ok((exons_by_cs, introns_by_cs))
}

fn build_strand_region_mask(
    tx_codes: &[u8],
    strand: Strand,
    exons: &[(usize, usize)],
    introns: &[(usize, usize)],
) -> Vec<u8> {
    let len = tx_codes.len();
    let mut region = vec![0u8; len];
    let orient = |&(lo, hi): &(usize, usize)| -> Option<(usize, usize)> {
        let (a, b) = if strand == Strand::Plus {
            (lo.min(len), hi.min(len))
        } else {
            (len.saturating_sub(hi), len.saturating_sub(lo))
        };
        (b > a).then_some((a, b))
    };
    let tx_introns: Vec<(usize, usize)> = introns.iter().filter_map(orient).collect();
    for &(lo, hi) in &tx_introns {
        region[lo..hi].fill(2);
    }
    for (lo, hi) in exons.iter().filter_map(orient) {
        region[lo..hi].fill(1);
    }
    for &(lo, hi) in &tx_introns {
        let span = hi - lo;
        if span >= 2 {
            region[lo..lo + 2].fill(3);
            region[hi - 2..hi].fill(4);
        } else if span == 1 {
            region[lo] = 3;
        }
    }
    for (r, &c) in region.iter_mut().zip(tx_codes) {
        if c >= 4 {
            *r = 0;
        }
    }
    region
}

pub fn quantify_region_energy(
    fasta: &Path,
    gff: Option<&Path>,
    specs: &[(bool, f64)],
) -> Result<Vec<RegionEnergyRow>, String> {
    let genome = read_fasta(fasta)?;
    let hws: Vec<(bool, usize)> = specs
        .iter()
        .map(|&(is_approx, p)| (is_approx, (p * 0.5).round().max(1.0) as usize))
        .collect();
    let n_specs = specs.len();
    let (exons_by_cs, introns_by_cs) = match gff {
        Some(p) => parse_gff_exon_intron_intervals(p)?,
        None => (HashMap::new(), HashMap::new()),
    };
    let has_gff = gff.is_some();

    let contigs: Vec<(&String, &Vec<u8>)> = genome.iter().collect();
    let (total_sums, total_counts, genome_sums, genome_bp) = contigs
        .par_iter()
        .map(|&(name, codes)| {
            let mut sums = vec![[0.0f64; 4]; n_specs];
            let mut counts = [0u64; 4];
            let mut g_sums = vec![0.0f64; n_specs];
            let mut g_bp = 0u64;
            if codes.is_empty() {
                return (sums, counts, g_sums, g_bp);
            }
            let strands: &[Strand] = if has_gff {
                &[Strand::Plus, Strand::Minus]
            } else {
                &[Strand::Plus]
            };
            for &strand in strands {
                let exons = exons_by_cs
                    .get(&(name.clone(), strand))
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let introns = introns_by_cs
                    .get(&(name.clone(), strand))
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let count_genome = strand == Strand::Plus;
                if !count_genome && exons.is_empty() && introns.is_empty() {
                    continue;
                }
                let rev_buf;
                let tx_codes: &[u8] = if strand == Strand::Plus {
                    codes
                } else {
                    rev_buf = revcomp(codes);
                    &rev_buf
                };
                let region = if has_gff && (!exons.is_empty() || !introns.is_empty()) {
                    build_strand_region_mask(tx_codes, strand, exons, introns)
                } else {
                    Vec::new()
                };
                if count_genome {
                    g_bp += tx_codes.iter().filter(|&&c| c < 4).count() as u64;
                }
                for &r in &region {
                    if (1..=4).contains(&r) {
                        counts[(r - 1) as usize] += 1;
                    }
                }
                let prefix = ComplexPrefix::from_codes(tx_codes, |c| map_base(c, 0));
                let len = tx_codes.len();
                for (s_idx, &(is_approx, hw)) in hws.iter().enumerate() {
                    let mut gs = 0.0f64;
                    let mut rs = [0.0f64; 4];
                    if !region.is_empty() {
                        for pos in 0..len {
                            let r = region[pos];
                            let valid_g = count_genome && tx_codes[pos] < 4;
                            if r == 0 && !valid_g {
                                continue;
                            }
                            let z = prefix.eval_dwt_at(pos as i64, hw, is_approx);
                            let e = z.re * z.re + z.im * z.im;
                            if (1..=4).contains(&r) {
                                rs[(r - 1) as usize] += e;
                            }
                            if valid_g {
                                gs += e;
                            }
                        }
                    } else if count_genome {
                        for (pos, &code) in tx_codes.iter().enumerate() {
                            if code < 4 {
                                let z = prefix.eval_dwt_at(pos as i64, hw, is_approx);
                                gs += z.re * z.re + z.im * z.im;
                            }
                        }
                    }
                    g_sums[s_idx] += gs;
                    for k in 0..4 {
                        sums[s_idx][k] += rs[k];
                    }
                }
            }
            (sums, counts, g_sums, g_bp)
        })
        .reduce(
            || {
                (
                    vec![[0.0f64; 4]; n_specs],
                    [0u64; 4],
                    vec![0.0f64; n_specs],
                    0u64,
                )
            },
            |mut a, b| {
                for i in 0..n_specs {
                    for k in 0..4 {
                        a.0[i][k] += b.0[i][k];
                    }
                    a.2[i] += b.2[i];
                }
                for k in 0..4 {
                    a.1[k] += b.1[k];
                }
                a.3 += b.3;
                a
            },
        );

    let mut rows = Vec::with_capacity(n_specs);
    for (s_idx, &(is_approx, period)) in specs.iter().enumerate() {
        let div = |sum: f64, cnt: u64| if cnt > 0 { sum / cnt as f64 } else { 0.0 };
        rows.push(RegionEnergyRow {
            is_approx,
            period,
            genome_mean: div(genome_sums[s_idx], genome_bp),
            exon_mean: div(total_sums[s_idx][0], total_counts[0]),
            intron_mean: div(total_sums[s_idx][1], total_counts[1]),
            ss5_mean: div(total_sums[s_idx][2], total_counts[2]),
            ss3_mean: div(total_sums[s_idx][3], total_counts[3]),
            genome_bp,
            exon_bp: total_counts[0],
            intron_bp: total_counts[1],
            ss5_bp: total_counts[2],
            ss3_bp: total_counts[3],
        });
    }
    Ok(rows)
}

type CdsTxByContig = HashMap<String, Vec<(Strand, Vec<(usize, usize)>)>>;

fn parse_cds_transcripts(gff: &Path) -> Result<CdsTxByContig, String> {
    let mut reader = TextReader::open(gff).map_err(|e| format!("{}: {e}", gff.display()))?;
    let mut transcripts: TxSpanMap = HashMap::new();
    let mut line = String::new();
    while reader
        .reader()
        .read_line(&mut line)
        .map_err(|e| format!("{}: {e}", gff.display()))?
        > 0
    {
        if line.starts_with("##FASTA") {
            break;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if !trimmed.is_empty() && !trimmed.starts_with('#') {
            let cols: Vec<&str> = trimmed.split('\t').collect();
            if cols.len() == 9
                && cols[2] == "CDS"
                && let (Ok(a), Ok(b), Some(strand)) = (
                    cols[3].parse::<usize>(),
                    cols[4].parse::<usize>(),
                    Strand::parse(cols[6]),
                )
                && a >= 1
                && a <= b
            {
                let attrs = parse_attributes(cols[8]);
                if let Some(parents) = attrs.get("Parent") {
                    for parent in parents.split(',').filter(|p| !p.is_empty()) {
                        transcripts
                            .entry(parent.to_owned())
                            .or_insert_with(|| (cols[0].to_owned(), strand, Vec::new()))
                            .2
                            .push((a - 1, b));
                    }
                }
            }
        }
        line.clear();
    }
    reader
        .finish()
        .map_err(|e| format!("{}: {e}", gff.display()))?;

    let mut by_contig: CdsTxByContig = HashMap::new();
    for (seqid, strand, mut cds) in transcripts.into_values() {
        if !cds.is_empty() {
            cds.sort_unstable();
            by_contig.entry(seqid).or_default().push((strand, cds));
        }
    }
    Ok(by_contig)
}

fn shuffle_cds_introns(genome: &mut Genome, by_contig: &CdsTxByContig, seed: u64) {
    let mut rng = Rng64::new(seed);
    let mut contigs: Vec<String> = genome.keys().cloned().collect();
    contigs.sort();
    for contig in contigs {
        let Some(txs) = by_contig.get(&contig) else {
            continue;
        };
        let seq = genome.get_mut(&contig).unwrap();
        let len = seq.len();
        let mut raw_spans: Vec<(usize, usize)> = Vec::new();
        for (_, cds) in txs {
            for pair in cds.windows(2) {
                let lo = pair[0].1;
                let hi = pair[1].0;
                if hi > lo + 4 && hi <= len {
                    raw_spans.push((lo + 2, hi - 2));
                }
            }
        }
        if raw_spans.is_empty() {
            continue;
        }
        raw_spans.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::new();
        let (mut cur_s, mut cur_e) = raw_spans[0];
        for &(s, e) in &raw_spans[1..] {
            if s <= cur_e {
                cur_e = cur_e.max(e);
            } else {
                merged.push((cur_s, cur_e));
                cur_s = s;
                cur_e = e;
            }
        }
        merged.push((cur_s, cur_e));
        for (s, e) in merged {
            let sub = &mut seq[s..e];
            if sub.iter().all(|&b| b < 4) {
                rng.shuffle(sub);
            } else {
                let mut valid_idx: Vec<usize> = Vec::new();
                let mut valid_vals: Vec<u8> = Vec::new();
                for (i, &b) in sub.iter().enumerate() {
                    if b < 4 {
                        valid_idx.push(i);
                        valid_vals.push(b);
                    }
                }
                if valid_vals.len() > 1 {
                    rng.shuffle(&mut valid_vals);
                    for (idx, val) in valid_idx.into_iter().zip(valid_vals) {
                        sub[idx] = val;
                    }
                }
            }
        }
    }
}

struct SiteCoords {
    donor_pos: Vec<(usize, u8, usize)>,
    donor_neg: Vec<(usize, u8, usize)>,
    acceptor_pos: Vec<(usize, u8, usize)>,
    acceptor_neg: Vec<(usize, u8, usize)>,
}

fn collect_cds_site_coords(
    contig_names: &[String],
    genome: &Genome,
    by_contig: &CdsTxByContig,
) -> SiteCoords {
    let mut donor_pos = Vec::new();
    let mut donor_neg = Vec::new();
    let mut acceptor_pos = Vec::new();
    let mut acceptor_neg = Vec::new();

    for (cid, contig) in contig_names.iter().enumerate() {
        let Some(txs) = by_contig.get(contig) else {
            continue;
        };
        let seq_fwd = &genome[contig];
        let len = seq_fwd.len();
        if len < 2 {
            continue;
        }
        let mut pos_donor = [vec![false; len], vec![false; len]];
        let mut pos_acc = [vec![false; len], vec![false; len]];
        let mut gene_mask = [vec![false; len], vec![false; len]];
        for (strand, cds) in txs {
            let lo = cds[0].0;
            let hi = cds.last().unwrap().1.min(len);
            if *strand == Strand::Plus {
                gene_mask[0][lo..hi].fill(true);
            } else {
                let r_lo = len.saturating_sub(hi);
                let r_hi = len.saturating_sub(lo);
                gene_mask[1][r_lo..r_hi].fill(true);
            }
            for pair in cds.windows(2) {
                let (e0, s1) = (pair[0].1, pair[1].0);
                if s1 > e0 && s1 <= len {
                    if *strand == Strand::Plus {
                        if e0 < len {
                            pos_donor[0][e0] = true;
                        }
                        pos_acc[0][s1 - 1] = true;
                    } else {
                        pos_donor[1][len - s1] = true;
                        if e0 < len {
                            pos_acc[1][len - 1 - e0] = true;
                        }
                    }
                }
            }
        }
        let seq_rev = revcomp(seq_fwd);
        let seqs = [seq_fwd.as_slice(), seq_rev.as_slice()];
        for s_idx in 0..2 {
            let seq = seqs[s_idx];
            let gm = &gene_mask[s_idx];
            let pd = &pos_donor[s_idx];
            let pa = &pos_acc[s_idx];
            for i in 0..len - 1 {
                let b0 = seq[i];
                let b1 = seq[i + 1];
                if b0 == 2 && b1 == 3 {
                    let center = i;
                    if pd[center] {
                        donor_pos.push((cid, s_idx as u8, center));
                    } else if gm[center] {
                        donor_neg.push((cid, s_idx as u8, center));
                    }
                } else if b0 == 0 && b1 == 2 {
                    let center = i + 1;
                    if pa[center] {
                        acceptor_pos.push((cid, s_idx as u8, center));
                    } else if gm[center] {
                        acceptor_neg.push((cid, s_idx as u8, center));
                    }
                }
            }
        }
    }
    SiteCoords {
        donor_pos,
        donor_neg,
        acceptor_pos,
        acceptor_neg,
    }
}

fn split_indices(
    total: usize,
    fit_samples: usize,
    eval_samples: usize,
    rng: &mut Rng64,
) -> (Vec<usize>, Vec<usize>) {
    if total == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut perm: Vec<usize> = (0..total).collect();
    rng.shuffle(&mut perm);
    let n_fit = total.min(fit_samples);
    let fit = perm[..n_fit].to_vec();
    let eval = if eval_samples > 0 && n_fit < total {
        let n_eval = (total - n_fit).min(eval_samples);
        perm[n_fit..n_fit + n_eval].to_vec()
    } else {
        Vec::new()
    };
    (fit, eval)
}

pub struct Ss4ClassData {
    pub x_fit: Vec<f32>,
    pub y_fit: Vec<i8>,
    pub x_eval: Vec<f32>,
    pub y_eval: Vec<i8>,
    pub dim: usize,
}

pub fn load_ss_4class(
    fasta: &Path,
    gff: &Path,
    fit_samples: usize,
    eval_samples: usize,
    seed: u64,
    extra_half_width: usize,
    shuffle_introns: bool,
) -> Result<Ss4ClassData, String> {
    let mut genome = read_fasta(fasta)?;
    let by_contig = parse_cds_transcripts(gff)?;
    if shuffle_introns {
        shuffle_cds_introns(&mut genome, &by_contig, seed);
    }
    let mut contig_names: Vec<String> = genome.keys().cloned().collect();
    contig_names.sort();
    let coords = collect_cds_site_coords(&contig_names, &genome, &by_contig);

    let mut rng = Rng64::new(seed);
    let classes: [(&[SitePoint], i8, usize); 4] = [
        (&coords.donor_pos, 0, 0),
        (&coords.donor_neg, 2, 0),
        (&coords.acceptor_pos, 1, 1),
        (&coords.acceptor_neg, 3, 1),
    ];

    let mut fit_requests: Vec<(usize, u8, usize, i8)> = Vec::new();
    let mut eval_requests: Vec<(usize, u8, usize, i8)> = Vec::new();
    for (items, cls_id, shift) in classes {
        let (fi, ei) = split_indices(items.len(), fit_samples, eval_samples, &mut rng);
        for idx in fi {
            let (cid, s, c) = items[idx];
            fit_requests.push((cid, s, c - shift, cls_id));
        }
        for idx in ei {
            let (cid, s, c) = items[idx];
            eval_requests.push((cid, s, c - shift, cls_id));
        }
    }

    let dim = SITE_FEAT_DIM + if extra_half_width > 0 { 6 } else { 0 };
    let extract = |reqs: &[(usize, u8, usize, i8)]| -> (Vec<f32>, Vec<i8>) {
        if reqs.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut grouped: BTreeMap<(usize, u8), Vec<(usize, i8)>> = BTreeMap::new();
        for &(cid, s, dinuc_start, cls) in reqs {
            grouped
                .entry((cid, s))
                .or_default()
                .push((dinuc_start, cls));
        }
        let jobs: Vec<StrandJob> = grouped.into_iter().collect();
        let parts: Vec<(Vec<f32>, Vec<i8>)> = jobs
            .par_iter()
            .map(|&((cid, s), ref pts)| {
                let fwd = &genome[&contig_names[cid]];
                let rev_buf;
                let tx: &[u8] = if s == 0 {
                    fwd
                } else {
                    rev_buf = revcomp(fwd);
                    &rev_buf
                };
                let index = HaarIndex::new(tx);
                let mut x = vec![0.0f32; pts.len() * dim];
                let mut y = Vec::with_capacity(pts.len());
                let mut buf = vec![0.0f64; dim];
                for (row, &(dinuc_start, cls)) in pts.iter().enumerate() {
                    index.eval_site_features_extra(
                        dinuc_start as i64 + 1,
                        extra_half_width as i64,
                        &mut buf,
                    );
                    let dst = &mut x[row * dim..(row + 1) * dim];
                    for (d, &v) in dst.iter_mut().zip(&buf) {
                        *d = v as f32;
                    }
                    y.push(cls);
                }
                (x, y)
            })
            .collect();
        let mut x_all = Vec::with_capacity(reqs.len() * dim);
        let mut y_all = Vec::with_capacity(reqs.len());
        for (x, y) in parts {
            x_all.extend_from_slice(&x);
            y_all.extend_from_slice(&y);
        }
        (x_all, y_all)
    };

    let (x_fit, y_fit) = extract(&fit_requests);
    let (x_eval, y_eval) = extract(&eval_requests);
    Ok(Ss4ClassData {
        x_fit,
        y_fit,
        x_eval,
        y_eval,
        dim,
    })
}

pub struct SsBinaryDwtData {
    pub donor_x_fit: Vec<f32>,
    pub donor_y_fit: Vec<i8>,
    pub donor_x_eval: Vec<f32>,
    pub donor_y_eval: Vec<i8>,
    pub acceptor_x_fit: Vec<f32>,
    pub acceptor_y_fit: Vec<i8>,
    pub acceptor_x_eval: Vec<f32>,
    pub acceptor_y_eval: Vec<i8>,
    pub dim: usize,
}

pub fn load_ss_binary_dwt(
    fasta: &Path,
    gff: &Path,
    fit_samples: usize,
    eval_samples: usize,
    seed: u64,
    paired_offsets: &[i64],
) -> Result<SsBinaryDwtData, String> {
    let genome = read_fasta(fasta)?;
    let by_contig = parse_cds_transcripts(gff)?;
    let mut contig_names: Vec<String> = genome.keys().cloned().collect();
    contig_names.sort();
    let coords = collect_cds_site_coords(&contig_names, &genome, &by_contig);

    let offsets: Vec<i64> = if paired_offsets.is_empty() {
        vec![0]
    } else {
        paired_offsets.to_vec()
    };
    let single_dim = HAAR_HALF_WIDTHS.len() * 2 * 6;
    let dim = single_dim * offsets.len();

    let mut rng = Rng64::new(seed);
    let extract_pair = |pos: &[(usize, u8, usize)], neg: &[(usize, u8, usize)], rng: &mut Rng64| {
        let (p_fit, p_eval) = split_indices(pos.len(), fit_samples, eval_samples, rng);
        let (n_fit, n_eval) = split_indices(neg.len(), fit_samples, eval_samples, rng);
        let build_reqs = |pi: &[usize], ni: &[usize]| {
            let mut v = Vec::with_capacity(pi.len() + ni.len());
            for &i in pi {
                let (cid, s, c) = pos[i];
                v.push((cid, s, c, 1i8));
            }
            for &i in ni {
                let (cid, s, c) = neg[i];
                v.push((cid, s, c, 0i8));
            }
            v
        };
        let run = |reqs: &[(usize, u8, usize, i8)]| -> (Vec<f32>, Vec<i8>) {
            if reqs.is_empty() {
                return (Vec::new(), Vec::new());
            }
            let mut grouped: BTreeMap<(usize, u8), Vec<(usize, i8)>> = BTreeMap::new();
            for &(cid, s, c, lbl) in reqs {
                grouped.entry((cid, s)).or_default().push((c, lbl));
            }
            let jobs: Vec<StrandJob> = grouped.into_iter().collect();
            let parts: Vec<(Vec<f32>, Vec<i8>)> = jobs
                .par_iter()
                .map(|&((cid, s), ref pts)| {
                    let fwd = &genome[&contig_names[cid]];
                    let rev_buf;
                    let tx: &[u8] = if s == 0 {
                        fwd
                    } else {
                        rev_buf = revcomp(fwd);
                        &rev_buf
                    };
                    let prefixes: [ComplexPrefix; 3] = std::array::from_fn(|mi| {
                        let col = INDEP_MAPS[mi];
                        ComplexPrefix::from_codes(tx, |c| MAPPINGS[(c as usize).min(4)][col])
                    });
                    let mut x = vec![0.0f32; pts.len() * dim];
                    let mut y = Vec::with_capacity(pts.len());
                    for (row, &(center, lbl)) in pts.iter().enumerate() {
                        let mut col_idx = row * dim;
                        for &off in &offsets {
                            let pos = center as i64 + off;
                            for &hw in &HAAR_HALF_WIDTHS {
                                for is_approx in [false, true] {
                                    for pref in &prefixes {
                                        let z = pref.eval_dwt_at(pos, hw, is_approx);
                                        x[col_idx] = z.re as f32;
                                        x[col_idx + 1] = z.im as f32;
                                        col_idx += 2;
                                    }
                                }
                            }
                        }
                        y.push(lbl);
                    }
                    (x, y)
                })
                .collect();
            let mut x_all = Vec::with_capacity(reqs.len() * dim);
            let mut y_all = Vec::with_capacity(reqs.len());
            for (x, y) in parts {
                x_all.extend_from_slice(&x);
                y_all.extend_from_slice(&y);
            }
            (x_all, y_all)
        };
        let (xf, yf) = run(&build_reqs(&p_fit, &n_fit));
        let (xe, ye) = run(&build_reqs(&p_eval, &n_eval));
        (xf, yf, xe, ye)
    };

    let (donor_x_fit, donor_y_fit, donor_x_eval, donor_y_eval) =
        extract_pair(&coords.donor_pos, &coords.donor_neg, &mut rng);
    let (acceptor_x_fit, acceptor_y_fit, acceptor_x_eval, acceptor_y_eval) =
        extract_pair(&coords.acceptor_pos, &coords.acceptor_neg, &mut rng);

    Ok(SsBinaryDwtData {
        donor_x_fit,
        donor_y_fit,
        donor_x_eval,
        donor_y_eval,
        acceptor_x_fit,
        acceptor_y_fit,
        acceptor_x_eval,
        acceptor_y_eval,
        dim,
    })
}

pub type Interval = (usize, usize, usize, Strand);

pub struct StackedAbsPayload {
    pub rel_dir: String,
    pub boundary: String,
    pub component: String,
    pub rows: usize,
    pub n_widths: usize,
    pub win_len: usize,
    pub interval_count: usize,
    pub data: Vec<f32>,
}

pub struct StackedRoiPayload {
    pub rel_dir: String,
    pub component: String,
    pub contig: String,
    pub start: usize,
    pub end: usize,
    pub strand: char,
    pub upstream_flank: usize,
    pub downstream_flank: usize,
    pub body_end: usize,
    pub view_span: usize,
    pub n_widths: usize,
    pub n_bins: usize,
    pub panel: Vec<f64>,
    pub matching_exons: Vec<Vec<(usize, usize)>>,
}

pub struct StackedConfig {
    pub fasta: std::path::PathBuf,
    pub gff: Option<std::path::PathBuf>,
    pub representative_models: Option<std::path::PathBuf>,
    pub plots: Vec<String>,
    pub regions: Vec<String>,
    pub components: Vec<String>,
    pub periods: Vec<f64>,
    pub mapping: usize,
    pub rows: usize,
    pub radius: usize,
    pub seed: u64,
    pub flank: usize,
    pub pixels: usize,
}

fn sort_intervals(intervals: &mut [Interval]) {
    intervals.sort_unstable_by(|a, b| (a.2 - a.1).cmp(&(b.2 - b.1)).then_with(|| a.cmp(b)));
}

fn merge_u64_spans(mut spans: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    if spans.is_empty() {
        return Vec::new();
    }
    spans.sort_unstable();
    let mut merged = vec![spans[0]];
    for &(s, e) in &spans[1..] {
        let last = merged.last_mut().unwrap();
        if s <= last.1 + 1 {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }
    merged
}

struct StackedGenome {
    lens: Vec<usize>,
    offs: Vec<u64>,
    exon_sets: HashMap<String, Vec<Interval>>,
    has_repeats: bool,
    excl: HashMap<(bool, bool), Vec<(u64, u64)>>,
    splice_sites: HashMap<usize, Vec<usize>>,
    transcript_exons: Vec<Vec<Interval>>,
}

fn parse_stacked_gff(
    gff_path: &Path,
    name_to_id: &HashMap<String, usize>,
    lens: &[usize],
    offs: &[u64],
    rep_models: Option<&HashSet<String>>,
) -> Result<StackedGenome, String> {
    let mut reader =
        TextReader::open(gff_path).map_err(|e| format!("{}: {e}", gff_path.display()))?;
    let mut gene_ids: HashSet<String> = HashSet::new();
    let mut rrna_ids: HashSet<String> = HashSet::new();
    let mut parents_by_id: HashMap<String, Vec<String>> = HashMap::new();
    let mut tx_rep_flag: HashMap<String, bool> = HashMap::new();
    let mut exon_rows: Vec<(usize, usize, usize, Strand, Vec<String>)> = Vec::new();
    let mut rep_spans: Vec<(u64, u64)> = Vec::new();
    let mut line = String::new();

    while reader
        .reader()
        .read_line(&mut line)
        .map_err(|e| format!("{}: {e}", gff_path.display()))?
        > 0
    {
        if line.starts_with('#') {
            if line.trim_end_matches(&['\r', '\n'][..]) == "##FASTA" {
                break;
            }
            line.clear();
            continue;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if !trimmed.is_empty() {
            let cols: Vec<&str> = trimmed.split('\t').collect();
            if cols.len() == 9 {
                let ftype = cols[2];
                if matches!(ftype, "repeat_region" | "mobile_element")
                    && let Some(&cid) = name_to_id.get(cols[0])
                    && let (Ok(s), Ok(e)) = (cols[3].parse::<usize>(), cols[4].parse::<usize>())
                    && s >= 1
                    && e >= s
                    && e <= lens[cid]
                {
                    let off = offs[cid];
                    rep_spans.push((off + s as u64, off + e as u64));
                }
                let attrs = parse_attributes(cols[8]);
                let parents: Vec<String> = attrs
                    .get("Parent")
                    .map(|v| {
                        v.split(',')
                            .filter(|p| !p.is_empty())
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                let is_rrna = ftype == "rRNA"
                    || attrs.get("gbkey").map(String::as_str) == Some("rRNA")
                    || attrs.get("biotype").map(String::as_str) == Some("rRNA")
                    || attrs.get("gene_biotype").map(String::as_str) == Some("rRNA")
                    || attrs
                        .get("product")
                        .is_some_and(|v| v.ends_with("ribosomal RNA"))
                    || attrs
                        .get("description")
                        .is_some_and(|v| v.ends_with("ribosomal RNA"));
                if let Some(ident) = attrs.get("ID").filter(|s| !s.is_empty()) {
                    parents_by_id.insert(ident.clone(), parents.clone());
                    if ftype == "gene" {
                        gene_ids.insert(ident.clone());
                    }
                    if is_rrna {
                        rrna_ids.insert(ident.clone());
                    }
                    if let Some(rm) = rep_models {
                        let matched = rm.contains(ident)
                            || attrs.get("Name").is_some_and(|v| rm.contains(v))
                            || attrs.get("transcript_id").is_some_and(|v| rm.contains(v))
                            || attrs.get("orig_transcript_id").is_some_and(|v| {
                                rm.contains(v)
                                    || v.split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
                                        .any(|tok| rm.contains(tok))
                            });
                        if matched {
                            tx_rep_flag.insert(ident.clone(), true);
                        }
                    } else if let Some(tag) = attrs.get("tag")
                        && tag
                            .split(',')
                            .any(|t| matches!(t.trim(), "MANE Select" | "RefSeq Select"))
                    {
                        tx_rep_flag.insert(ident.clone(), true);
                    }
                }
                if !is_rrna
                    && ftype == "exon"
                    && let Some(&cid) = name_to_id.get(cols[0])
                    && let (Ok(s), Ok(e), Some(strand)) = (
                        cols[3].parse::<usize>(),
                        cols[4].parse::<usize>(),
                        Strand::parse(cols[6]),
                    )
                    && s >= 1
                    && e >= s
                    && e <= lens[cid]
                {
                    exon_rows.push((cid, s, e, strand, parents));
                }
            }
        }
        line.clear();
    }
    reader
        .finish()
        .map_err(|e| format!("{}: {e}", gff_path.display()))?;

    let mut anc_cache: HashMap<String, (Vec<String>, bool)> = HashMap::new();
    let resolve = |parent: &str, cache: &mut HashMap<String, (Vec<String>, bool)>| {
        if let Some(val) = cache.get(parent) {
            return val.clone();
        }
        let mut seen: HashSet<&str> = HashSet::new();
        let mut pending = vec![parent];
        let mut genes = Vec::new();
        let mut rrna = false;
        while let Some(cur) = pending.pop() {
            if !seen.insert(cur) {
                continue;
            }
            if rrna_ids.contains(cur) {
                rrna = true;
            }
            if gene_ids.contains(cur) {
                genes.push(cur.to_owned());
            } else if let Some(ps) = parents_by_id.get(cur) {
                for p in ps {
                    pending.push(p.as_str());
                }
            }
        }
        cache.insert(parent.to_owned(), (genes.clone(), rrna));
        (genes, rrna)
    };

    let mut all_exons: HashSet<Interval> = HashSet::new();
    let mut tx_exons: HashMap<String, Vec<Interval>> = HashMap::new();
    for (cid, s, e, st, parents) in exon_rows {
        let resolved: Vec<(Vec<String>, bool)> =
            parents.iter().map(|p| resolve(p, &mut anc_cache)).collect();
        if resolved.iter().any(|(_, r)| *r) {
            continue;
        }
        let iv = (cid, s, e, st);
        all_exons.insert(iv);
        for (parent, (genes, _)) in parents.into_iter().zip(resolved) {
            if !genes.is_empty() {
                tx_exons.entry(parent).or_default().push(iv);
            }
        }
    }
    if all_exons.is_empty() {
        return Err("No exon features found in GFF3".into());
    }

    let mut sites: HashMap<usize, HashSet<usize>> = HashMap::new();
    let mut single_exons: HashSet<Interval> = HashSet::new();
    let mut first_exons: HashSet<Interval> = HashSet::new();
    let mut last_exons: HashSet<Interval> = HashSet::new();
    let mut first_last_start: HashSet<Interval> = HashSet::new();
    let mut first_last_end: HashSet<Interval> = HashSet::new();
    let mut introns: HashSet<Interval> = HashSet::new();
    let mut tx_introns: HashMap<String, HashSet<Interval>> = HashMap::new();
    let mut gene_txs: HashMap<String, Vec<String>> = HashMap::new();
    let mut transcript_exons: Vec<Vec<Interval>> = Vec::with_capacity(tx_exons.len());

    for (parent, mut raw_exons) in tx_exons {
        raw_exons.sort_unstable_by_key(|x| (x.1, x.2));
        raw_exons.dedup();
        let (cid, _, _, strand) = raw_exons[0];
        let plus = strand == Strand::Plus;
        let len = lens[cid];
        for site in [
            raw_exons[0].1,
            raw_exons[0].1 + 1,
            raw_exons.last().unwrap().2.saturating_sub(1),
            raw_exons.last().unwrap().2,
        ] {
            if site >= 1 && site <= len {
                sites.entry(cid).or_default().insert(site - 1);
            }
        }
        let mut cur_introns: HashSet<Interval> = HashSet::new();
        for pair in raw_exons.windows(2) {
            let lo = pair[0].2 + 1;
            let hi = pair[1].1.saturating_sub(1);
            if hi >= lo {
                let iv = (cid, lo, hi, strand);
                introns.insert(iv);
                cur_introns.insert(iv);
                for site in [lo, lo + 1, hi.saturating_sub(1), hi] {
                    if site >= lo && site <= hi && site >= 1 && site <= len {
                        sites.entry(cid).or_default().insert(site - 1);
                    }
                }
            }
        }
        tx_introns.insert(parent.clone(), cur_introns);
        let (genes, _) = resolve(&parent, &mut anc_cache);
        for g in genes {
            gene_txs.entry(g).or_default().push(parent.clone());
        }
        let f_pos = if plus {
            raw_exons[0].1
        } else {
            raw_exons.last().unwrap().2
        };
        let l_pos = if plus {
            raw_exons.last().unwrap().2
        } else {
            raw_exons[0].1
        };
        let f_match: Vec<Interval> = raw_exons
            .iter()
            .copied()
            .filter(|x| (if plus { x.1 } else { x.2 }) == f_pos)
            .collect();
        let l_match: Vec<Interval> = raw_exons
            .iter()
            .copied()
            .filter(|x| (if plus { x.2 } else { x.1 }) == l_pos)
            .collect();
        first_exons.extend(f_match.iter().copied());
        last_exons.extend(l_match.iter().copied());
        if raw_exons.len() < 2 {
            single_exons.extend(raw_exons.iter().copied());
        } else {
            first_last_start.extend(f_match.iter().copied());
            first_last_end.extend(l_match.iter().copied());
        }
        sort_intervals(&mut raw_exons);
        transcript_exons.push(raw_exons);
    }

    let exon_spans: Vec<(u64, u64)> = all_exons
        .iter()
        .map(|&(cid, s, e, _)| (offs[cid] + s as u64, offs[cid] + e as u64))
        .collect();
    let intron_spans: Vec<(u64, u64)> = introns
        .iter()
        .map(|&(cid, s, e, _)| (offs[cid] + s as u64, offs[cid] + e as u64))
        .collect();
    let mut excl = HashMap::new();
    excl.insert((false, false), merge_u64_spans(exon_spans.clone()));
    let mut ex_in = exon_spans.clone();
    ex_in.extend_from_slice(&intron_spans);
    excl.insert((false, true), merge_u64_spans(ex_in.clone()));
    let has_repeats = !rep_spans.is_empty();
    if has_repeats {
        let mut ex_rep = exon_spans;
        ex_rep.extend_from_slice(&rep_spans);
        excl.insert((true, false), merge_u64_spans(ex_rep));
        ex_in.extend_from_slice(&rep_spans);
        excl.insert((true, true), merge_u64_spans(ex_in));
    }

    let mut rep_introns: HashSet<Interval> = HashSet::new();
    let mut non_rep_cand: HashSet<Interval> = HashSet::new();
    for tids in gene_txs.values() {
        let rep_tids: Vec<&String> = tids
            .iter()
            .filter(|t| *tx_rep_flag.get(*t).unwrap_or(&false))
            .collect();
        if rep_tids.is_empty() {
            continue;
        }
        let mut g_rep: HashSet<Interval> = HashSet::new();
        for t in rep_tids {
            if let Some(s) = tx_introns.get(t) {
                g_rep.extend(s.iter().copied());
            }
        }
        rep_introns.extend(g_rep.iter().copied());
        for t in tids {
            if let Some(s) = tx_introns.get(t) {
                for iv in s {
                    if !g_rep.contains(iv) {
                        non_rep_cand.insert(*iv);
                    }
                }
            }
        }
    }
    let introns_non_rep: HashSet<Interval> = non_rep_cand
        .into_iter()
        .filter(|iv| !rep_introns.contains(iv))
        .collect();

    let to_sorted = |set: HashSet<Interval>| {
        let mut v: Vec<Interval> = set.into_iter().collect();
        sort_intervals(&mut v);
        v
    };
    let mut exon_sets = HashMap::new();
    exon_sets.insert("exons".into(), to_sorted(all_exons));
    exon_sets.insert("introns".into(), to_sorted(introns));
    exon_sets.insert("introns-non-rep".into(), to_sorted(introns_non_rep));
    exon_sets.insert("single-exons".into(), to_sorted(single_exons));
    exon_sets.insert("first-exons".into(), to_sorted(first_exons));
    exon_sets.insert("last-exons".into(), to_sorted(last_exons));
    exon_sets.insert("first-last-start".into(), to_sorted(first_last_start));
    exon_sets.insert("first-last-end".into(), to_sorted(first_last_end));

    let splice_sites = sites
        .into_iter()
        .map(|(cid, set)| {
            let mut v: Vec<usize> = set.into_iter().collect();
            v.sort_unstable();
            (cid, v)
        })
        .collect();

    Ok(StackedGenome {
        lens: lens.to_vec(),
        offs: offs.to_vec(),
        exon_sets,
        has_repeats,
        excl,
        splice_sites,
        transcript_exons,
    })
}

fn parse_region_specs(
    specs: &[String],
    name_to_id: &HashMap<String, usize>,
    lens: &[usize],
) -> Result<Vec<Interval>, String> {
    let mut intervals = Vec::new();
    for spec in specs {
        let p = Path::new(spec);
        if p.is_file() {
            let mut reader = TextReader::open(p).map_err(|e| format!("{spec}: {e}"))?;
            let mut line = String::new();
            while reader
                .reader()
                .read_line(&mut line)
                .map_err(|e| format!("{spec}: {e}"))?
                > 0
            {
                let t = line.trim_end_matches(&['\r', '\n'][..]);
                if !t.is_empty()
                    && !t.starts_with('#')
                    && !t.starts_with("track")
                    && !t.starts_with("browser")
                {
                    let fields: Vec<&str> = t.split('\t').collect();
                    if fields.len() < 3 {
                        return Err(format!("Expected >=3 BED columns in {spec}"));
                    }
                    let &cid = name_to_id
                        .get(fields[0])
                        .ok_or_else(|| format!("Unknown contig: {}", fields[0]))?;
                    let s = fields[1]
                        .parse::<usize>()
                        .map_err(|e| format!("{spec}: {e}"))?
                        + 1;
                    let e = fields[2]
                        .parse::<usize>()
                        .map_err(|e| format!("{spec}: {e}"))?;
                    let st = fields
                        .get(5)
                        .and_then(|v| Strand::parse(v))
                        .unwrap_or(Strand::Plus);
                    if s < 1 || e < s || e > lens[cid] {
                        return Err(format!("Invalid interval {s}-{e}"));
                    }
                    intervals.push((cid, s, e, st));
                }
                line.clear();
            }
            reader.finish().map_err(|e| format!("{spec}: {e}"))?;
        } else {
            let parts: Vec<&str> = spec.split(':').collect();
            if !(parts.len() == 2 || parts.len() == 3) || !parts[1].contains('-') {
                return Err(format!("Invalid region spec: {spec}"));
            }
            let &cid = name_to_id
                .get(parts[0])
                .ok_or_else(|| format!("Unknown contig: {}", parts[0]))?;
            let (a, b) = parts[1].split_once('-').unwrap();
            let s = a
                .replace(',', "")
                .parse::<usize>()
                .map_err(|e| format!("{spec}: {e}"))?;
            let e = b
                .replace(',', "")
                .parse::<usize>()
                .map_err(|e| format!("{spec}: {e}"))?;
            let st = if parts.len() == 3 {
                Strand::parse(parts[2]).ok_or_else(|| format!("Invalid strand: {}", parts[2]))?
            } else {
                Strand::Plus
            };
            if s < 1 || e < s || e > lens[cid] {
                return Err(format!("Invalid interval {s}-{e}"));
            }
            intervals.push((cid, s, e, st));
        }
    }
    if intervals.is_empty() {
        return Err("No regions found".into());
    }
    Ok(intervals)
}

fn sample_controls(
    sg: &StackedGenome,
    codes_by_cid: &[Vec<u8>],
    seed: u64,
    aggt: bool,
    length_offset: usize,
    repeat_free: bool,
    gtag: bool,
) -> Result<Vec<Interval>, String> {
    let use_motifs = aggt || gtag;
    let end_margin = if gtag { 0 } else { 2 };
    let excl = &sg.excl[&(repeat_free && sg.has_repeats, gtag)];
    let feature_type = if gtag { "introns" } else { "exons" };
    let required_lengths: Vec<usize> = sg.exon_sets[feature_type]
        .iter()
        .map(|&(_, s, e, _)| e - s + 1 + length_offset)
        .collect();
    let n_req = required_lengths.len();
    let mut rng = Rng64::new(seed);

    let mut cand_pos: [Vec<(usize, usize)>; 2] = [Vec::new(), Vec::new()];
    let mut end_sites: [Vec<u64>; 2] = [Vec::new(), Vec::new()];
    if use_motifs {
        let (motifs, start_shift, end_shift) = if gtag {
            ([(2u8, 3u8, 0u8, 2u8), (1u8, 3u8, 0u8, 1u8)], 1usize, 2u64)
        } else {
            ([(0u8, 2u8, 2u8, 3u8), (0u8, 1u8, 1u8, 3u8)], 3usize, 0u64)
        };
        for (cid, seq) in codes_by_cid.iter().enumerate() {
            if seq.len() < 3 {
                continue;
            }
            let off = sg.offs[cid];
            for (si, &(s0, s1, e0, e1)) in motifs.iter().enumerate() {
                for i in 0..seq.len() - 1 {
                    let (b0, b1) = (seq[i], seq[i + 1]);
                    if b0 == s0 && b1 == s1 && i + start_shift <= seq.len() {
                        cand_pos[si].push((cid, i + start_shift));
                    }
                    if b0 == e0 && b1 == e1 {
                        end_sites[si].push(i as u64 + end_shift + off);
                    }
                }
            }
        }
        end_sites[0].sort_unstable();
        end_sites[1].sort_unstable();
    }

    let mut cum_weights = Vec::with_capacity(sg.lens.len());
    let mut acc = 0.0f64;
    for &l in &sg.lens {
        acc += l as f64;
        cum_weights.push(acc);
    }
    let total_w = *cum_weights.last().unwrap_or(&1.0);

    let mut result: Vec<Option<Interval>> = vec![None; n_req];
    let mut remaining: Vec<usize> = (0..n_req).collect();
    let outside_excl = |gs: u64, ge: u64| -> bool {
        let idx = excl.partition_point(|&(es, _)| es <= ge);
        idx == 0 || excl[idx - 1].1 < gs
    };

    for _ in 0..200 {
        if remaining.is_empty() {
            break;
        }
        let mut next_rem = Vec::new();
        for &req_i in &remaining {
            let req_len = required_lengths[req_i];
            let si = usize::from(rng.next_f64() >= 0.5);
            let strand = if si == 0 { Strand::Plus } else { Strand::Minus };
            let placed = if use_motifs {
                if cand_pos[si].is_empty() || end_sites[si].is_empty() {
                    None
                } else {
                    let (cid, start) = cand_pos[si][rng.next_usize(cand_pos[si].len())];
                    let end = start + req_len - 1;
                    let ge = sg.offs[cid] + end as u64;
                    if end + end_margin <= sg.lens[cid]
                        && end_sites[si].binary_search(&ge).is_ok()
                        && outside_excl(sg.offs[cid] + start as u64, ge)
                    {
                        Some((cid, start, end, strand))
                    } else {
                        None
                    }
                }
            } else {
                let r = rng.next_f64() * total_w;
                let cid = cum_weights
                    .partition_point(|&w| w <= r)
                    .min(sg.lens.len() - 1);
                let clen = sg.lens[cid];
                if clen >= req_len {
                    let start = rng.next_usize(clen - req_len + 1) + 1;
                    let end = start + req_len - 1;
                    if outside_excl(sg.offs[cid] + start as u64, sg.offs[cid] + end as u64) {
                        Some((cid, start, end, strand))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some(iv) = placed {
                result[req_i] = Some(iv);
            } else {
                next_rem.push(req_i);
            }
        }
        remaining = next_rem;
    }

    let out: Vec<Interval> = result.into_iter().flatten().collect();
    if out.is_empty() {
        return Err("Could not place any control intervals".into());
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn aggregate_boundaries(
    intervals: &[Interval],
    lens: &[usize],
    plus_mats: &[Vec<f32>],
    minus_mats: Option<&[Vec<f32>]>,
    n_w: usize,
    rows: usize,
    radius: usize,
    is_phase: bool,
) -> (Vec<f32>, usize) {
    let mut ordered = intervals.to_vec();
    sort_intervals(&mut ordered);
    let n_iv = ordered.len();
    let row_count = rows.min(n_iv);
    let win_len = 2 * radius + 1;
    let slice_val = |cid: usize, strand: Strand, pos: usize, w: usize| -> f32 {
        if strand == Strand::Plus {
            plus_mats[cid][pos * n_w + w]
        } else if let Some(mm) = minus_mats {
            mm[cid][pos * n_w + w]
        } else {
            let p = lens[cid] - 1 - pos;
            plus_mats[cid][p * n_w + w]
        }
    };

    let row_chunks: Vec<Vec<f32>> = (0..row_count)
        .into_par_iter()
        .map(|ri| {
            let e0 = (ri * n_iv) / row_count;
            let e1 = ((ri + 1) * n_iv) / row_count;
            let batch = &ordered[e0..e1];
            let cell_n = 2 * n_w * win_len;
            let mut out_row = vec![f32::NAN; cell_n];
            if is_phase {
                let mut cos_t = vec![0.0f64; cell_n];
                let mut sin_t = vec![0.0f64; cell_n];
                let mut cnt = vec![0u64; cell_n];
                for &(cid, start, end, strand) in batch {
                    let clen = lens[cid];
                    let first = if strand == Strand::Plus {
                        start - 1
                    } else {
                        clen - end
                    };
                    let last = first + end - start + 1;
                    for (bi, center) in [(0usize, first), (1usize, last - 1)] {
                        let left = center as isize - radius as isize;
                        let right = center as isize + radius as isize + 1;
                        let cl = left.max(0) as usize;
                        let cr = (right.min(clen as isize)).max(0) as usize;
                        for pos in cl..cr {
                            let dx = (pos as isize - left) as usize;
                            for w in 0..n_w {
                                let v = slice_val(cid, strand, pos, w) as f64;
                                if v.is_finite() {
                                    let idx = (bi * n_w + w) * win_len + dx;
                                    cos_t[idx] += v.cos();
                                    sin_t[idx] += v.sin();
                                    cnt[idx] += 1;
                                }
                            }
                        }
                    }
                }
                for i in 0..cell_n {
                    if cnt[i] > 0 {
                        out_row[i] = sin_t[i].atan2(cos_t[i]) as f32;
                    }
                }
            } else {
                let mut tot = vec![0.0f64; cell_n];
                let mut cnt = vec![0u64; cell_n];
                for &(cid, start, end, strand) in batch {
                    let clen = lens[cid];
                    let first = if strand == Strand::Plus {
                        start - 1
                    } else {
                        clen - end
                    };
                    let last = first + end - start + 1;
                    for (bi, center) in [(0usize, first), (1usize, last - 1)] {
                        let left = center as isize - radius as isize;
                        let right = center as isize + radius as isize + 1;
                        let cl = left.max(0) as usize;
                        let cr = (right.min(clen as isize)).max(0) as usize;
                        for pos in cl..cr {
                            let dx = (pos as isize - left) as usize;
                            for w in 0..n_w {
                                let v = slice_val(cid, strand, pos, w) as f64;
                                if v.is_finite() {
                                    let idx = (bi * n_w + w) * win_len + dx;
                                    tot[idx] += v;
                                    cnt[idx] += 1;
                                }
                            }
                        }
                    }
                }
                for i in 0..cell_n {
                    if cnt[i] > 0 {
                        out_row[i] = (tot[i] / cnt[i] as f64).ln_1p() as f32;
                    }
                }
            }
            out_row
        })
        .collect();

    let mut flat = Vec::with_capacity(row_count * 2 * n_w * win_len);
    for r in row_chunks {
        flat.extend_from_slice(&r);
    }
    (flat, row_count)
}

fn resample_mean_log1p(values: &[f32], n_pos: usize, n_w: usize, bins: usize) -> Vec<f64> {
    let mut cum = vec![0.0f64; (n_pos + 1) * n_w];
    for i in 0..n_pos {
        for w in 0..n_w {
            cum[(i + 1) * n_w + w] = cum[i * n_w + w] + values[i * n_w + w] as f64;
        }
    }
    let step = n_pos as f64 / bins as f64;
    let interp = |edge: f64, w: usize| -> f64 {
        let lo = (edge.floor() as usize).min(n_pos);
        let frac = edge - lo as f64;
        let v_lo = if lo < n_pos {
            values[lo * n_w + w] as f64
        } else {
            0.0
        };
        cum[lo * n_w + w] + frac * v_lo
    };
    let mut panel = vec![0.0f64; n_w * bins];
    for b in 0..bins {
        let e0 = b as f64 * step;
        let e1 = (b + 1) as f64 * step;
        for w in 0..n_w {
            let mean = (interp(e1, w) - interp(e0, w)) / step;
            panel[w * bins + b] = mean.ln_1p();
        }
    }
    panel
}

pub fn compute_stacked_plots(
    cfg: &StackedConfig,
) -> Result<(Vec<StackedAbsPayload>, Vec<StackedRoiPayload>), String> {
    let genome = read_fasta(&cfg.fasta)?;
    let mut names: Vec<String> = genome.keys().cloned().collect();
    names.sort();
    let name_to_id: HashMap<String, usize> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), i))
        .collect();
    let codes_orig: Vec<Vec<u8>> = names.iter().map(|n| genome[n].clone()).collect();
    let lens: Vec<usize> = codes_orig.iter().map(Vec::len).collect();
    let mut offs = Vec::with_capacity(lens.len());
    let mut off = 0u64;
    for &l in &lens {
        offs.push(off);
        off += l as u64;
    }

    let rep_models = match &cfg.representative_models {
        Some(p) => {
            let mut reader = TextReader::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
            let mut set = HashSet::new();
            let mut line = String::new();
            while reader
                .reader()
                .read_line(&mut line)
                .map_err(|e| format!("{}: {e}", p.display()))?
                > 0
            {
                let t = line.trim();
                if !t.is_empty()
                    && !t.starts_with('#')
                    && let Some(tok) = t.split_whitespace().next()
                {
                    set.insert(tok.to_owned());
                }
                line.clear();
            }
            reader
                .finish()
                .map_err(|e| format!("{}: {e}", p.display()))?;
            Some(set)
        }
        None => None,
    };

    let sg = match &cfg.gff {
        Some(p) => Some(parse_stacked_gff(
            p,
            &name_to_id,
            &lens,
            &offs,
            rep_models.as_ref(),
        )?),
        None => None,
    };

    let region_intervals = if cfg.plots.iter().any(|p| p == "regions") {
        Some(parse_region_specs(&cfg.regions, &name_to_id, &lens)?)
    } else {
        None
    };

    let hws: Vec<usize> = cfg
        .periods
        .iter()
        .map(|&p| (p * 0.5).round().max(1.0) as usize)
        .collect();
    let n_w = hws.len();
    let win_len = 2 * cfg.radius + 1;

    let orig_plots: Vec<&String> = cfg
        .plots
        .iter()
        .filter(|p| !p.ends_with("-mutated") && !p.ends_with("-shuffled"))
        .collect();
    let mut_plots: Vec<&String> = cfg
        .plots
        .iter()
        .filter(|p| p.ends_with("-mutated"))
        .collect();
    let shuf_plots: Vec<&String> = cfg
        .plots
        .iter()
        .filter(|p| p.ends_with("-shuffled"))
        .collect();

    let mut abs_out = Vec::new();
    let mut roi_out = Vec::new();

    for (mode, plot_group) in [
        ("original", orig_plots),
        ("mutated", mut_plots),
        ("shuffled", shuf_plots),
    ] {
        if plot_group.is_empty() {
            continue;
        }
        let codes_cur: Vec<Vec<u8>> = match mode {
            "mutated" => {
                let g = sg.as_ref().ok_or("Mutated plot requires GFF")?;
                let mut rng = Rng64::new(cfg.seed);
                let mut mutated = codes_orig.clone();
                for (cid, seq) in mutated.iter_mut().enumerate() {
                    if let Some(sites) = g.splice_sites.get(&cid) {
                        for &idx in sites {
                            let cur = seq[idx];
                            if cur < 4 {
                                let pick = rng.next_usize(3) as u8;
                                seq[idx] = pick + u8::from(pick >= cur);
                            } else {
                                seq[idx] = rng.next_usize(4) as u8;
                            }
                        }
                    }
                }
                mutated
            }
            "shuffled" => {
                let g = sg.as_ref().ok_or("Shuffled plot requires GFF")?;
                let mut rng = Rng64::new(cfg.seed);
                let mut shuffled = codes_orig.clone();
                let mut spans_by_cid: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
                for &(cid, lo, hi, _) in &g.exon_sets["introns"] {
                    let s = lo.saturating_sub(1);
                    let e = hi.min(lens[cid]);
                    if e > s {
                        spans_by_cid.entry(cid).or_default().push((s, e));
                    }
                }
                for (cid, mut raw) in spans_by_cid {
                    raw.sort_unstable();
                    let mut merged = vec![raw[0]];
                    for &(s, e) in &raw[1..] {
                        let last = merged.last_mut().unwrap();
                        if s <= last.1 {
                            last.1 = last.1.max(e);
                        } else {
                            merged.push((s, e));
                        }
                    }
                    for (s, e) in merged {
                        let sub = &mut shuffled[cid][s..e];
                        if sub.iter().all(|&b| b < 4) {
                            rng.shuffle(sub);
                        } else {
                            let mut idxs = Vec::new();
                            let mut vals = Vec::new();
                            for (i, &b) in sub.iter().enumerate() {
                                if b < 4 {
                                    idxs.push(i);
                                    vals.push(b);
                                }
                            }
                            if vals.len() > 1 {
                                rng.shuffle(&mut vals);
                                for (i, v) in idxs.into_iter().zip(vals) {
                                    sub[i] = v;
                                }
                            }
                        }
                    }
                }
                shuffled
            }
            _ => codes_orig.clone(),
        };

        for component in &cfg.components {
            let is_approx = component.starts_with("approx");
            let is_phase = component.ends_with("phase");
            let plus_mats: Vec<Vec<f32>> = codes_cur
                .par_iter()
                .map(|c| haar_dwt_scalogram(c, &hws, is_approx, is_phase, cfg.mapping))
                .collect();
            let minus_mats: Option<Vec<Vec<f32>>> = if is_phase {
                Some(
                    codes_cur
                        .par_iter()
                        .map(|c| {
                            let rc = revcomp(c);
                            haar_dwt_scalogram(&rc, &hws, is_approx, true, cfg.mapping)
                        })
                        .collect(),
                )
            } else {
                None
            };

            let mut push_abs = |intervals: &[Interval], rel_dir: String, boundaries: &[usize]| {
                let (flat, rc) = aggregate_boundaries(
                    intervals,
                    &lens,
                    &plus_mats,
                    minus_mats.as_deref(),
                    n_w,
                    cfg.rows,
                    cfg.radius,
                    is_phase,
                );
                for &bi in boundaries {
                    let bname = if bi == 0 { "start" } else { "end" };
                    let mut panel = Vec::with_capacity(rc * n_w * win_len);
                    for r in 0..rc {
                        let base = (r * 2 + bi) * n_w * win_len;
                        panel.extend_from_slice(&flat[base..base + n_w * win_len]);
                    }
                    abs_out.push(StackedAbsPayload {
                        rel_dir: rel_dir.clone(),
                        boundary: bname.into(),
                        component: component.clone(),
                        rows: rc,
                        n_widths: n_w,
                        win_len,
                        interval_count: intervals.len(),
                        data: panel,
                    });
                }
            };

            for plot_name in &plot_group {
                if plot_name.contains("no-repeat") && !sg.as_ref().is_some_and(|g| g.has_repeats) {
                    continue;
                }
                let rel_dir = format!("{plot_name}/{component}");
                if *plot_name == "regions" {
                    let ivs = region_intervals.as_ref().unwrap();
                    for &(cid, start, end, strand) in ivs {
                        let clen = lens[cid];
                        let first = if strand == Strand::Plus {
                            start - 1
                        } else {
                            clen - end
                        };
                        let last = first + end - start + 1;
                        let up = cfg.flank.min(first);
                        let down = cfg.flank.min(clen - last);
                        let s_idx = first - up;
                        let e_idx = last + down;
                        let view_span = e_idx - s_idx;
                        if view_span > 100_000 {
                            return Err("Region exceeds 100,000 bp (including flanks)".into());
                        }
                        let mut vals = vec![0.0f32; view_span * n_w];
                        for pos in s_idx..e_idx {
                            let dst = (pos - s_idx) * n_w;
                            if strand == Strand::Plus {
                                vals[dst..dst + n_w]
                                    .copy_from_slice(&plus_mats[cid][pos * n_w..(pos + 1) * n_w]);
                            } else if let Some(mm) = &minus_mats {
                                vals[dst..dst + n_w]
                                    .copy_from_slice(&mm[cid][pos * n_w..(pos + 1) * n_w]);
                            } else {
                                let rp = clen - 1 - pos;
                                vals[dst..dst + n_w]
                                    .copy_from_slice(&plus_mats[cid][rp * n_w..(rp + 1) * n_w]);
                            }
                        }
                        let bins = cfg.pixels.min(view_span);
                        let panel = resample_mean_log1p(&vals, view_span, n_w, bins);
                        let mut matching_exons = Vec::new();
                        if let Some(g) = &sg {
                            for tx in &g.transcript_exons {
                                let mut proj = Vec::new();
                                for &(ecid, es, ee, est) in tx {
                                    if ecid != cid || est != strand {
                                        continue;
                                    }
                                    let ef = if strand == Strand::Plus {
                                        es - 1
                                    } else {
                                        clen - ee
                                    };
                                    let el = ef + ee - es + 1;
                                    let x0 = ef.saturating_sub(s_idx);
                                    let x1 = el.saturating_sub(s_idx).min(view_span);
                                    if x1 > x0 {
                                        proj.push((x0, x1));
                                    }
                                }
                                if !proj.is_empty() {
                                    proj.sort_unstable();
                                    proj.dedup();
                                    matching_exons.push(proj);
                                }
                            }
                        }
                        roi_out.push(StackedRoiPayload {
                            rel_dir: rel_dir.clone(),
                            component: component.clone(),
                            contig: names[cid].clone(),
                            start,
                            end,
                            strand: if strand == Strand::Plus { '+' } else { '-' },
                            upstream_flank: up,
                            downstream_flank: down,
                            body_end: up + last - first,
                            view_span,
                            n_widths: n_w,
                            n_bins: bins,
                            panel,
                            matching_exons,
                        });
                    }
                    continue;
                }

                let g = sg.as_ref().ok_or("Plot requires GFF")?;
                if *plot_name == "first-last-exons" {
                    let fe = &g.exon_sets["first-last-start"];
                    let le = &g.exon_sets["first-last-end"];
                    if fe.is_empty() || le.is_empty() {
                        return Err("No multi-exon features found for first-last-exons".into());
                    }
                    push_abs(fe, rel_dir.clone(), &[0]);
                    push_abs(le, rel_dir, &[1]);
                    continue;
                }

                let group = plot_name
                    .strip_suffix("-mutated")
                    .or_else(|| plot_name.strip_suffix("-shuffled"))
                    .unwrap_or(plot_name);
                let repeat_free = group.ends_with("-no-repeat");
                let base_group = group.strip_suffix("-no-repeat").unwrap_or(group);
                let is_aggt = plot_name.starts_with("control-aggt");
                let is_gtag = plot_name.starts_with("control-gtag");
                let reps: &[u64] = if is_aggt || is_gtag { &[1, 2] } else { &[0] };
                let length_offset = usize::from(base_group.ends_with("-p1"));

                for &rep in reps {
                    let rep_dir = if is_aggt || is_gtag {
                        format!("{rel_dir}/replicate-{rep}")
                    } else {
                        rel_dir.clone()
                    };
                    let selected = if is_gtag {
                        sample_controls(
                            g,
                            &codes_orig,
                            cfg.seed + rep - 1,
                            false,
                            0,
                            repeat_free,
                            true,
                        )?
                    } else if is_aggt {
                        sample_controls(
                            g,
                            &codes_orig,
                            cfg.seed + (length_offset as u64) * 2 + rep - 1,
                            true,
                            length_offset,
                            repeat_free,
                            false,
                        )?
                    } else if base_group == "control" {
                        sample_controls(g, &codes_orig, cfg.seed, false, 0, repeat_free, false)?
                    } else {
                        g.exon_sets
                            .get(group)
                            .cloned()
                            .ok_or_else(|| format!("Unknown plot group: {group}"))?
                    };
                    if selected.is_empty() {
                        return Err(format!("No {group} features found"));
                    }
                    push_abs(&selected, rep_dir, &[0, 1]);
                }
            }
        }
    }

    Ok((abs_out, roi_out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_sum_matches_direct_xcorr() {
        let seq = "ATGGCCGAATTCCGTACGTAACGTNNTTGGCCAAGTACGTACGTACGTTTAGGCTAACCGGTT";
        let (_, codes) = encode_dna(seq).unwrap();
        let sig: Vec<Complex64> = codes.iter().map(|&c| map_base(c, 0)).collect();
        let prefix = ComplexPrefix::from_codes(&codes, |c| map_base(c, 0));

        for &hw in &HAAR_HALF_WIDTHS {
            for is_approx in [false, true] {
                let kernel = build_haar_dwt_kernel(hw, is_approx);
                let r = kernel.len() as isize / 2;
                let n = sig.len() as isize;
                for pos in 0..sig.len() {
                    let mut re = 0.0;
                    let mut im = 0.0;
                    for (ki, &kv) in kernel.iter().enumerate() {
                        let u = ki as isize - r;
                        let si = pos as isize + u;
                        if si >= 0 && si < n {
                            let sv = sig[si as usize];
                            re += sv.re * kv.re - sv.im * kv.im;
                            im += sv.re * kv.im + sv.im * kv.re;
                        }
                    }
                    let fast = prefix.eval_dwt_at(pos as i64, hw, is_approx);
                    assert!(
                        (fast.re - re).abs() < 1e-12 && (fast.im - im).abs() < 1e-12,
                        "mismatch at hw={hw} approx={is_approx} pos={pos}: direct=({re},{im}) fast=({},{})",
                        fast.re,
                        fast.im
                    );
                }
            }
        }
    }

    #[test]
    fn ortho_specs_match_dim() {
        let (scales, kernels) = ortho_haar_specs();
        assert_eq!(scales.len(), SITE_FEAT_DIM);
        assert_eq!(kernels.len(), SITE_FEAT_DIM);
    }
}
