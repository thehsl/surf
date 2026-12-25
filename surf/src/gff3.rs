use std::io::Write;
use std::path::Path;

use crate::io::TextWriter;
use crate::restore::{PredictedGene, Span};
use crate::seq::Strand;

pub fn compute_cds_phases(cds: &[Span], strand: Strand) -> Vec<u8> {
    let (mut phases, mut cum) = (vec![0u8; cds.len()], 0i64);
    let mut step = |i: usize| {
        phases[i] = ((3 - (cum % 3)) % 3) as u8;
        cum += (cds[i].1 - cds[i].0 + 1).max(0);
    };
    if strand == Strand::Plus {
        (0..cds.len()).for_each(&mut step);
    } else {
        (0..cds.len()).rev().for_each(&mut step);
    }
    phases
}

pub fn write_gff3_to<W: Write + ?Sized>(
    writer: &mut W,
    source: &str,
    genes: &[PredictedGene],
    label: &str,
) -> Result<(), String> {
    writeln!(writer, "##gff-version 3").map_err(|e| format!("{label}: {e}"))?;
    for (idx, gene) in genes.iter().enumerate() {
        if gene.cds.is_empty() {
            continue;
        }
        let g_lo = gene.cds[0].0;
        let g_hi = gene.cds.last().unwrap().1;
        let st = gene.strand.as_str();
        let gid = format!("g{}", idx + 1);
        let tid = format!("t{}", idx + 1);
        let seqid = &gene.seqid;
        writeln!(
            writer,
            "{seqid}\t{source}\tgene\t{g_lo}\t{g_hi}\t.\t{st}\t.\tID={gid}"
        )
        .map_err(|e| format!("{label}: {e}"))?;
        writeln!(
            writer,
            "{seqid}\t{source}\tmRNA\t{g_lo}\t{g_hi}\t.\t{st}\t.\tID={tid};Parent={gid}"
        )
        .map_err(|e| format!("{label}: {e}"))?;
        let phases = compute_cds_phases(&gene.cds, gene.strand);
        for (ei, &(a, b)) in gene.cds.iter().enumerate() {
            writeln!(
                writer,
                "{seqid}\t{source}\texon\t{a}\t{b}\t.\t{st}\t.\tID={tid}.exon.{};Parent={tid}",
                ei + 1
            )
            .map_err(|e| format!("{label}: {e}"))?;
        }
        for (ei, &(a, b)) in gene.cds.iter().enumerate() {
            writeln!(
                writer,
                "{seqid}\t{source}\tCDS\t{a}\t{b}\t.\t{st}\t{}\tID={tid}.CDS.{};Parent={tid}",
                phases[ei],
                ei + 1
            )
            .map_err(|e| format!("{label}: {e}"))?;
        }
    }
    Ok(())
}

pub fn write_gff3(out_path: &Path, source: &str, genes: &[PredictedGene]) -> Result<(), String> {
    let label = out_path.display().to_string();
    let mut writer = TextWriter::create(out_path).map_err(|e| format!("{label}: {e}"))?;
    write_gff3_to(writer.writer(), source, genes, &label)?;
    writer.finish().map_err(|e| format!("{label}: {e}"))
}
