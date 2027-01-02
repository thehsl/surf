#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/data1/HS/270101-figure4-atlas}"
BENCH_DIR="${BENCH_DIR:-/data1/HS/261227-surf-figure3-bench}"

mkdir -p "$ROOT"/{data,logs,pbs,scripts,results,plots_data,.tmp,.uv_cache}
cd "$ROOT"
export PATH="/home/hyunsu.lim/.cargo/bin:/home/hyunsu.lim/.local/bin:/opt/bioapps/bin:$PATH"

if [ ! -x "$ROOT/time" ]; then
  cp -f /usr/bin/time "$ROOT/time"
  chmod +x "$ROOT/time"
fi

if [ ! -f "$ROOT/surf/Cargo.toml" ] && [ -d "$BENCH_DIR/surf" ]; then
  rsync -a --exclude target "$BENCH_DIR/surf/" "$ROOT/surf/"
fi
if [ ! -x "$ROOT/surf/target/release/surf" ]; then
  cargo build --release --manifest-path "$ROOT/surf/Cargo.toml"
fi

cat > "$ROOT/scripts/fig4_atlas.py" <<"PYEOF"
#!/usr/bin/env python3
from __future__ import annotations

import bisect
import csv
import gzip
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote

def pairwise(seq):
    return zip(seq, seq[1:])

NCBI = "https://ftp.ncbi.nlm.nih.gov/genomes/all"

def _ncbi_pair(rel_dir: str) -> tuple[str, str]:
    stem = rel_dir.rstrip("/").split("/")[-1]
    base = f"{NCBI}/{rel_dir.strip('/')}/{stem}"
    return (f"{base}_genomic.fna.gz", f"{base}_genomic.gff.gz")

SPECIES_PHYLO: list[tuple[int, str, str, str, str, str, str, float, str, str, str, str]] = [
    (0, "Ol", "Ostreococcus lucimarinus", "O. lucimarinus", "Plant", "Chlorophyta",
     "GCF_000092065.1", 13.2, *_ncbi_pair("GCF/000/092/065/GCF_000092065.1_ASM9206v1"), "", ""),
    (1, "Cr", "Chlamydomonas reinhardtii", "C. reinhardtii", "Plant", "Chlorophyta",
     "GCF_000002595.2", 111.1, *_ncbi_pair("GCF/000/002/595/GCF_000002595.2_Chlamydomonas_reinhardtii_v5.5"), "", ""),
    (2, "Mp", "Marchantia polymorpha", "M. polymorpha", "Plant", "Bryophyta",
     "MpTak_v6.1r2", 220.8,
     "https://marchantia.info/download/MpTak_v6.1r2/MpTak_v6.1r2.genome.fasta.gz",
     "https://marchantia.info/download/MpTak_v6.1r2/MpTak_v6.1r2.gff.gz", "", ""),
    (3, "Pp", "Physcomitrium patens", "P. patens", "Plant", "Bryophyta",
     "GCF_059467195.1", 481.4, *_ncbi_pair("GCF/059/467/195/GCF_059467195.1_ASM5946719v1"), "", ""),
    (4, "Sm", "Selaginella moellendorffii", "S. moellendorffii", "Plant", "Lycopodiopsida",
     "GCF_000143415.4", 212.3, *_ncbi_pair("GCF/000/143/415/GCF_000143415.4_v1.0"), "", ""),
    (5, "Atr", "Amborella trichopoda", "A. trichopoda", "Plant", "Basal angiosperm",
     "GCF_054954075.1", 700.3, *_ncbi_pair("GCF/054/954/075/GCF_054954075.1_AtrichopodaSantaCruz75HAP2_v2.0"), "", ""),
    (6, "Ma", "Musa acuminata", "M. acuminata", "Plant", "Monocots",
     "GCF_000313855.2", 472.2, *_ncbi_pair("GCF/000/313/855/GCF_000313855.2_ASM31385v2"), "", ""),
    (7, "Os", "Oryza sativa", "O. sativa", "Plant", "Monocots",
     "GCF_034140825.1", 386.3, *_ncbi_pair("GCF/034/140/825/GCF_034140825.1_ASM3414082v1"),
     "data/rice.agis1.0.fasta.gz", "data/rice.agis1.0.gff3.gz"),
    (8, "Bd", "Brachypodium distachyon", "B. distachyon", "Plant", "Monocots",
     "GCF_000005505.3", 271.2, *_ncbi_pair("GCF/000/005/505/GCF_000005505.3_Brachypodium_distachyon_v3.0"), "", ""),
    (9, "Sb", "Sorghum bicolor", "S. bicolor", "Plant", "Monocots",
     "GCF_000003195.3", 708.7, *_ncbi_pair("GCF/000/003/195/GCF_000003195.3_Sorghum_bicolor_NCBIv3"), "", ""),
    (10, "Zm", "Zea mays", "Z. mays", "Plant", "Monocots",
     "GCF_902167145.1", 2182.1, *_ncbi_pair("GCF/902/167/145/GCF_902167145.1_Zm-B73-REFERENCE-NAM-5.0"), "", ""),
    (11, "Nn", "Nelumbo nucifera", "N. nucifera", "Plant", "Eudicots (Asterids/basal)",
     "GCF_055504915.1", 815.2, *_ncbi_pair("GCF/055/504/915/GCF_055504915.1_China_Antique-T2T"), "", ""),
    (12, "Bv", "Beta vulgaris", "B. vulgaris", "Plant", "Eudicots (Asterids/basal)",
     "GCF_026745355.1", 568.8, *_ncbi_pair("GCF/026/745/355/GCF_026745355.1_EL10.2"), "", ""),
    (13, "Sl", "Solanum lycopersicum", "S. lycopersicum", "Plant", "Eudicots (Asterids/basal)",
     "GCF_036512215.1", 832.8, *_ncbi_pair("GCF/036/512/215/GCF_036512215.1_SLM_r2.1"), "", ""),
    (14, "Dc", "Daucus carota", "D. carota", "Plant", "Eudicots (Asterids/basal)",
     "GCF_001625215.2", 440.7, *_ncbi_pair("GCF/001/625/215/GCF_001625215.2_DH1_v3.0"), "", ""),
    (15, "Vv", "Vitis vinifera", "V. vinifera", "Plant", "Eudicots (Rosids)",
     "GCF_030704535.1", 494.9, *_ncbi_pair("GCF/030/704/535/GCF_030704535.1_ASM3070453v1"), "", ""),
    (16, "Gm", "Glycine max", "G. max", "Plant", "Eudicots (Rosids)",
     "GCF_000004515.6", 978.4, *_ncbi_pair("GCF/000/004/515/GCF_000004515.6_Glycine_max_v4.0"), "", ""),
    (17, "Pt", "Populus trichocarpa", "P. trichocarpa", "Plant", "Eudicots (Rosids)",
     "GCF_000002775.5", 392.2, *_ncbi_pair("GCF/000/002/775/GCF_000002775.5_P.trichocarpa_v4.1"), "", ""),
    (18, "Cs", "Citrus sinensis", "C. sinensis", "Plant", "Eudicots (Rosids)",
     "GCF_022201045.2", 299.0, *_ncbi_pair("GCF/022/201/045/GCF_022201045.2_DVS_A1.0"), "", ""),
    (19, "At", "Arabidopsis thaliana", "A. thaliana", "Plant", "Eudicots (Rosids)",
     "GCA_978657495.1", 142.5, *_ncbi_pair("GCA/978/657/495/GCA_978657495.1_TAIR12"),
     "data/arabidopsis.col-cc.fasta.gz", "data/arabidopsis.col-cc.gff3.gz"),
    (20, "Nv", "Nematostella vectensis", "N. vectensis", "Animal", "Cnidaria",
     "GCF_932526225.1", 269.4, *_ncbi_pair("GCF/932/526/225/GCF_932526225.1_jaNemVect1.1"), "", ""),
    (21, "Ami", "Acropora millepora", "A. millepora", "Animal", "Cnidaria",
     "GCF_013753865.1", 475.4, *_ncbi_pair("GCF/013/753/865/GCF_013753865.1_Amil_v2.1"), "", ""),
    (22, "Cg", "Crassostrea gigas", "C. gigas", "Animal", "Spiralia",
     "GCF_963853765.1", 564.0, *_ncbi_pair("GCF/963/853/765/GCF_963853765.1_xbMagGiga1.1"), "", ""),
    (23, "Pc", "Pomacea canaliculata", "P. canaliculata", "Animal", "Spiralia",
     "GCF_003073045.1", 440.1, *_ncbi_pair("GCF/003/073/045/GCF_003073045.1_ASM307304v1"), "", ""),
    (24, "Ce", "Caenorhabditis elegans", "C. elegans", "Animal", "Nematoda",
     "GCF_000002985.6", 100.3, *_ncbi_pair("GCF/000/002/985/GCF_000002985.6_WBcel235"),
     ".tmp/plot_bench/data/whole_genome/celegans.fasta.gz", ".tmp/plot_bench/data/whole_genome/celegans.gff3.gz"),
    (25, "Tu", "Tetranychus urticae", "T. urticae", "Animal", "Arthropoda",
     "GCF_039701765.1", 89.3, *_ncbi_pair("GCF/039/701/765/GCF_039701765.1_NJAU_TeUrti_SD_1.0"), "", ""),
    (26, "Dp", "Daphnia pulex", "D. pulex", "Animal", "Arthropoda",
     "GCF_021134715.1", 133.2, *_ncbi_pair("GCF/021/134/715/GCF_021134715.1_ASM2113471v1"), "", ""),
    (27, "Ame", "Apis mellifera", "A. mellifera", "Animal", "Arthropoda",
     "GCF_003254395.2", 225.2, *_ncbi_pair("GCF/003/254/395/GCF_003254395.2_Amel_HAv3.1"), "", ""),
    (28, "Bm", "Bombyx mori", "B. mori", "Animal", "Arthropoda",
     "GCF_030269925.1", 461.7, *_ncbi_pair("GCF/030/269/925/GCF_030269925.1_ASM3026992v2"), "", ""),
    (29, "Dm", "Drosophila melanogaster", "D. melanogaster", "Animal", "Arthropoda",
     "GCF_000001215.4", 143.7, *_ncbi_pair("GCF/000/001/215/GCF_000001215.4_Release_6_plus_ISO1_MT"),
     ".tmp/plot_bench/data/whole_genome/fly.fasta.gz", ".tmp/plot_bench/data/whole_genome/fly.gff3.gz"),
    (30, "Sp", "Strongylocentrotus purpuratus", "S. purpuratus", "Animal", "Deuterostome inv.",
     "GCF_000002235.5", 921.8, *_ncbi_pair("GCF/000/002/235/GCF_000002235.5_Spur_5.0"), "", ""),
    (31, "Ci", "Ciona intestinalis", "C. intestinalis", "Animal", "Deuterostome inv.",
     "GCF_018327825.1", 140.3, *_ncbi_pair("GCF/018/327/825/GCF_018327825.1_ASM1832782v2"), "", ""),
    (32, "Dr", "Danio rerio", "D. rerio", "Animal", "Vertebrata",
     "GCF_052040795.2", 1455.3, *_ncbi_pair("GCF/052/040/795/GCF_052040795.2_GRCz13ab"), "", ""),
    (33, "Ola", "Oryzias latipes", "O. latipes", "Animal", "Vertebrata",
     "GCF_053564925.1", 863.4, *_ncbi_pair("GCF/053/564/925/GCF_053564925.1_Olatipes_Hd-rR_3.1"), "", ""),
    (34, "Xt", "Xenopus tropicalis", "X. tropicalis", "Animal", "Vertebrata",
     "GCF_000004195.4", 1451.3, *_ncbi_pair("GCF/000/004/195/GCF_000004195.4_UCB_Xtro_10.0"), "", ""),
    (35, "Ac", "Anolis carolinensis", "A. carolinensis", "Animal", "Vertebrata",
     "GCF_035594765.1", 1850.7, *_ncbi_pair("GCF/035/594/765/GCF_035594765.1_rAnoCar3.1.pri"), "", ""),
    (36, "Gg", "Gallus gallus", "G. gallus", "Animal", "Vertebrata",
     "GCF_016699485.2", 1053.3, *_ncbi_pair("GCF/016/699/485/GCF_016699485.2_bGalGal1.mat.broiler.GRCg7b"), "", ""),
    (37, "Oa", "Ornithorhynchus anatinus", "O. anatinus", "Animal", "Vertebrata",
     "GCF_004115215.2", 1859.3, *_ncbi_pair("GCF/004/115/215/GCF_004115215.2_mOrnAna1.pri.v4"), "", ""),
    (38, "Mm", "Mus musculus", "M. musculus", "Animal", "Vertebrata",
     "GCF_000001635.27", 2728.2, *_ncbi_pair("GCF/000/001/635/GCF_000001635.27_GRCm39"), "", ""),
    (39, "Hs", "Homo sapiens", "H. sapiens", "Animal", "Vertebrata",
     "GCF_009914755.1", 3117.3, *_ncbi_pair("GCF/009/914/755/GCF_009914755.1_T2T-CHM13v2.0"),
     "data/human.t2t-chm13v2.0.fasta.gz", "data/human.t2t-chm13v2.0.gff3.gz"),
]

PHYLO_NEWICK = (
    "(((Ol,Cr),(((Mp,Pp),Sm),(Atr,((Ma,((Os,Bd),(Sb,Zm))),"
    "(Nn,((Bv,(Sl,Dc)),(Vv,((Gm,Pt),(Cs,At))))))))),"
    "((Nv,Ami),(((Cg,Pc),(Ce,(Tu,(Dp,(Ame,(Bm,Dm)))))),"
    "(Sp,(Ci,((Dr,Ola),(Xt,((Ac,Gg),(Oa,(Mm,Hs))))))))))"
)

def open_text(path: str | Path):
    p = str(path)
    return gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, "rt", encoding="utf-8")

def parse_attrs(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in raw.split(";"):
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        k = k.strip()
        if k.endswith("ID") and len(k) > 2 and k[:-2].isdigit():
            k = "ID"
        out[k] = unquote(v.strip())
    return out

def merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged

def extract_intron_sites(seqid: str, strand: str, spans: list[tuple[int, int]]) -> list[tuple[str, str, str, int, int]]:
    if strand not in ("+", "-"):
        return []
    out: list[tuple[str, str, str, int, int]] = []
    for (_, a_end), (b_start, _) in pairwise(merge_spans(spans)):
        if b_start < a_end + 3:
            continue
        left, right = (a_end + 1, a_end + 2), (b_start - 2, b_start - 1)
        d, a = (left, right) if strand == "+" else (right, left)
        out.append((seqid, strand, "donor", d[0], d[1]))
        out.append((seqid, strand, "acceptor", a[0], a[1]))
    return out

def cmd_manifest(out_tsv: Path) -> None:
    by_size = sorted(SPECIES_PHYLO, key=lambda r: (-r[7], r[0]))
    top5 = by_size[:5]
    canaries = [r for r in SPECIES_PHYLO if r[1] in ("Ol", "At")]
    canaries.sort(key=lambda r: r[7])
    used = {r[1] for r in top5} | {r[1] for r in canaries}
    rest = [r for r in by_size if r[1] not in used]
    ordered = top5 + canaries + rest
    assert len(ordered) == 40
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_tsv, "wt", encoding="utf-8", newline="\n") as fh:
        for task_id, row in enumerate(ordered, 1):
            pidx, code, sci, short, king, clade, acc, mb, fa_u, gff_u, lfa, lgff = row
            fh.write(
                "\t".join([
                    str(task_id), str(pidx), code, sci, short, king, clade,
                    acc, f"{mb:.1f}", fa_u, gff_u, lfa or "-", lgff or "-",
                ]) + "\n"
            )

def cmd_prep_rep(code: str, fasta_path: Path, gff_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_lens: dict[str, int] = {}
    cur_id: str | None = None
    cur_len = 0
    with open_text(fasta_path) as fh:
        for ln in fh:
            if ln.startswith(">"):
                if cur_id is not None:
                    seq_lens[cur_id] = cur_len
                cur_id = ln[1:].strip().split()[0]
                cur_len = 0
            else:
                cur_len += len(ln.strip())
    if cur_id is not None:
        seq_lens[cur_id] = cur_len
    genome_bp = sum(seq_lens.values())
    if genome_bp == 0:
        raise RuntimeError(f"{code}: empty FASTA {fasta_path}")

    genes: dict[str, tuple[str, int, int, str, str, str]] = {}
    tx_meta: dict[str, tuple[str, str, int, int, str, int, bool]] = {}
    direct_gene_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
    direct_gene_cds: dict[str, int] = defaultdict(int)
    tx_exons: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    tx_cds_len: dict[str, int] = defaultdict(int)
    tx_bad: set[str] = set()
    order_idx = 0

    with open_text(gff_path) as fh:
        for ln in fh:
            if ln.startswith("##FASTA"):
                break
            if not ln or ln[0] == "#":
                continue
            cols = ln.rstrip("\r\n").split("\t")
            if len(cols) != 9:
                continue
            seqid, _, feat, s_s, e_s, _, strand, _, raw_attr = cols
            if seqid not in seq_lens or strand not in ("+", "-"):
                continue
            try:
                s, e = int(s_s), int(e_s)
            except ValueError:
                continue
            if s < 1 or s > e or e > seq_lens[seqid]:
                continue
            attrs = parse_attrs(raw_attr)
            exc = attrs.get("exception", "").lower()
            is_trans = "trans-splic" in exc or "trans_splic" in exc
            if feat == "gene":
                gid = attrs.get("ID", "").strip()
                if not gid or is_trans:
                    continue
                pbio = attrs.get("gene_biotype", attrs.get("biotype", "")).lower()
                if "pseudogene" in pbio or "transposable" in pbio:
                    continue
                sym = (
                    attrs.get("gene")
                    or attrs.get("Name")
                    or attrs.get("locus_tag")
                    or gid.removeprefix("gene-")
                ).strip()
                desc = attrs.get("description", attrs.get("product", "")).strip()
                genes[gid] = (seqid, s, e, strand, sym, desc)
            elif feat not in ("exon", "CDS", "region", "pseudogene", "cDNA_match", "match"):
                tid = attrs.get("ID", "").strip()
                if not tid:
                    continue
                for p in attrs.get("Parent", "").split(","):
                    p = p.strip()
                    if p in genes:
                        g_seq, gs, ge, g_st, _, _ = genes[p]
                        bad = is_trans or seqid != g_seq or strand != g_st or s < gs - 10000 or e > ge + 10000
                        tx_meta[tid] = (p, seqid, s, e, strand, order_idx, bad)
                        if bad:
                            tx_bad.add(tid)
                        order_idx += 1
                        break

    with open_text(gff_path) as fh:
        for ln in fh:
            if ln.startswith("##FASTA"):
                break
            if not ln or ln[0] == "#":
                continue
            cols = ln.rstrip("\r\n").split("\t")
            if len(cols) != 9 or cols[2] not in ("exon", "CDS"):
                continue
            seqid, _, feat, s_s, e_s, _, strand, _, raw_attr = cols
            if seqid not in seq_lens or strand not in ("+", "-"):
                continue
            try:
                s, e = int(s_s), int(e_s)
            except ValueError:
                continue
            if s < 1 or s > e or e > seq_lens[seqid]:
                continue
            attrs = parse_attrs(raw_attr)
            exc = attrs.get("exception", "").lower()
            is_trans = "trans-splic" in exc or "trans_splic" in exc
            span = e - s + 1
            for p in attrs.get("Parent", "").split(","):
                p = p.strip()
                if p in tx_meta:
                    gid, t_seq, _, _, t_st, _, _ = tx_meta[p]
                    _, gs, ge, _, _, _ = genes[gid]
                    if is_trans or seqid != t_seq or strand != t_st or s < gs - 10000 or e > ge + 10000:
                        tx_bad.add(p)
                        continue
                    if feat == "exon":
                        tx_exons[p].append((s, e, attrs.get("product", "")))
                    else:
                        tx_cds_len[p] += span
                elif p in genes:
                    g_seq, gs, ge, g_st, _, _ = genes[p]
                    if not is_trans and seqid == g_seq and strand == g_st and gs <= s and e <= ge:
                        if feat == "exon":
                            direct_gene_exons[p].append((s, e))
                        else:
                            direct_gene_cds[p] += span

    gene_txs: dict[str, list[str]] = defaultdict(list)
    tx_merged_exons: dict[str, list[tuple[int, int]]] = {}
    tx_product: dict[str, str] = {}
    for tid, (gid, _, _, _, _, _, _) in tx_meta.items():
        if tid in tx_bad or not tx_exons.get(tid):
            continue
        raw_ex = [(s, e) for s, e, _ in tx_exons[tid]]
        merged_ex = merge_spans(raw_ex)
        if any(b0 - a1 - 1 > 2_500_000 for (_, a1), (b0, _) in pairwise(merged_ex)):
            continue
        prods = [pr for _, _, pr in tx_exons[tid] if pr]
        if prods:
            tx_product[tid] = prods[0]
        tx_merged_exons[tid] = merged_ex
        gene_txs[gid].append(tid)

    for gid, raw_ex in direct_gene_exons.items():
        if gid not in gene_txs and raw_ex:
            g_seq, gs, ge, g_st, _, _ = genes[gid]
            syn_tid = f"{gid}.rep"
            tx_meta[syn_tid] = (gid, g_seq, gs, ge, g_st, order_idx, False)
            order_idx += 1
            tx_merged_exons[syn_tid] = merge_spans(raw_ex)
            tx_cds_len[syn_tid] = direct_gene_cds[gid]
            gene_txs[gid].append(syn_tid)

    rep_tx_by_gene: dict[str, str] = {}
    for gid, tids in gene_txs.items():
        best = max(
            tids,
            key=lambda t: (
                tx_cds_len[t],
                sum(e - s + 1 for s, e in tx_merged_exons[t]),
                tx_meta[t][3] - tx_meta[t][2] + 1,
                -tx_meta[t][5],
            ),
        )
        rep_tx_by_gene[gid] = best

    rep_gff = out_dir / f"{code}.rep.gff3"
    rep_sites: set[tuple[str, str, str, int, int]] = set()
    multi_iso_alt_sites: set[tuple[str, str, str, int, int]] = set()

    with open(rep_gff, "wt", encoding="utf-8", newline="\n") as out:
        out.write("##gff-version 3\n")
        for gid in sorted(rep_tx_by_gene, key=lambda g: (genes[g][0], genes[g][1], genes[g][2])):
            seqid, gs, ge, strand, sym, desc = genes[gid]
            rtid = rep_tx_by_gene[gid]
            rex = tx_merged_exons[rtid]
            prod = desc or tx_product.get(rtid, "")
            safe_sym = sym.replace(";", ",").replace("=", ":")
            safe_prod = prod.replace(";", ",").replace("=", ":")
            out.write(
                f"{seqid}\tSurfAtlas\tgene\t{gs}\t{ge}\t.\t{strand}\t.\t"
                f"ID={gid};Name={safe_sym};product={safe_prod}\n"
            )
            ts, te = rex[0][0], rex[-1][1]
            out.write(
                f"{seqid}\tSurfAtlas\tmRNA\t{ts}\t{te}\t.\t{strand}\t.\t"
                f"ID={rtid};Parent={gid};Name={safe_sym}\n"
            )
            for idx_e, (es, ee) in enumerate(rex, 1):
                out.write(
                    f"{seqid}\tSurfAtlas\texon\t{es}\t{ee}\t.\t{strand}\t.\t"
                    f"ID={rtid}.exon{idx_e};Parent={rtid}\n"
                )

            rs = set(extract_intron_sites(seqid, strand, rex))
            rep_sites.update(rs)
            tids = gene_txs[gid]
            if len(tids) >= 2:
                for otid in tids:
                    if otid == rtid:
                        continue
                    multi_iso_alt_sites.update(extract_intron_sites(seqid, strand, tx_merged_exons[otid]))

    heldout_alt_only = multi_iso_alt_sites - rep_sites
    alt_tsv = out_dir / f"{code}.heldout_alt_sites.tsv.gz"
    with gzip.open(alt_tsv, "wt", encoding="utf-8", newline="\n") as af:
        for seqid, strand, kind, s, e in sorted(heldout_alt_only):
            af.write(f"{seqid}\t{strand}\t{kind}\t{s}\t{e}\n")

    prep_meta = {
        "code": code,
        "genome_bp": genome_bp,
        "n_rep_genes": len(rep_tx_by_gene),
        "rep_donors": sum(1 for k in rep_sites if k[2] == "donor"),
        "rep_acceptors": sum(1 for k in rep_sites if k[2] == "acceptor"),
    }
    (out_dir / f"{code}.prep.json").write_text(json.dumps(prep_meta, indent=2), encoding="utf-8")
    print(json.dumps(prep_meta), flush=True)

def parse_wall_seconds(time_txt: Path) -> float:
    txt = time_txt.read_text(encoding="utf-8")
    m = re.search(r"Elapsed \(wall clock\) time.*?:\s*(?:(\d+):)?(\d+):([0-9.]+)", txt)
    if not m:
        raise RuntimeError(f"Could not parse wall time from {time_txt}")
    return int(m.group(1) or 0) * 3600.0 + int(m.group(2)) * 60.0 + float(m.group(3))

def cmd_eval_sp(code: str, out_dir: Path) -> None:
    prep = json.loads((out_dir / f"{code}.prep.json").read_text(encoding="utf-8"))
    rep_gff = out_dir / f"{code}.rep.gff3"
    pred_bed = out_dir / f"{code}.pred.bed.gz"
    alt_tsv = out_dir / f"{code}.heldout_alt_sites.tsv.gz"

    train_wall = parse_wall_seconds(out_dir / f"{code}.train.time.txt")
    pred_wall = parse_wall_seconds(out_dir / f"{code}.pred.time.txt")

    gene_meta: dict[str, tuple[str, str]] = {}
    tx_to_gene: dict[str, str] = {}
    gene_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)

    with open_text(rep_gff) as fh:
        for ln in fh:
            if not ln or ln[0] == "#":
                continue
            c = ln.rstrip("\r\n").split("\t")
            if len(c) != 9:
                continue
            a = parse_attrs(c[8])
            if c[2] == "gene":
                gene_meta[a["ID"]] = (c[0], c[6])
            elif c[2] == "mRNA":
                tx_to_gene[a["ID"]] = a["Parent"]
            elif c[2] == "exon":
                gid = tx_to_gene.get(a["Parent"], "")
                if gid:
                    gene_exons[gid].append((int(c[3]), int(c[4])))

    rep_sites: set[tuple[str, str, str, int, int]] = set()
    raw_gene_spans: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    raw_exon_spans: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)

    for gid, (seqid, strand) in gene_meta.items():
        exs = merge_spans(gene_exons[gid])
        if not exs:
            continue
        raw_gene_spans[(seqid, strand)].append((exs[0][0], exs[-1][1]))
        raw_exon_spans[(seqid, strand)].extend(exs)
        rep_sites.update(extract_intron_sites(seqid, strand, exs))

    def build_index(raw_map: dict[tuple[str, str], list[tuple[int, int]]]):
        idx = {}
        for k, sp in raw_map.items():
            m = merge_spans(sp)
            idx[k] = ([s for s, _ in m], [e for _, e in m])
        return idx

    gene_idx = build_index(raw_gene_spans)
    exon_idx = build_index(raw_exon_spans)

    def overlaps_merged(index_map, seqid: str, strand: str, s: int, e: int) -> bool:
        ent = index_map.get((seqid, strand))
        if ent is None:
            return False
        starts, ends = ent
        i = bisect.bisect_right(starts, e) - 1
        return i >= 0 and ends[i] >= s

    def inside_merged(index_map, seqid: str, strand: str, s: int, e: int) -> bool:
        ent = index_map.get((seqid, strand))
        if ent is None:
            return False
        starts, ends = ent
        i = bisect.bisect_right(starts, s) - 1
        return i >= 0 and e <= ends[i]

    heldout_alt: set[tuple[str, str, str, int, int]] = set()
    with open_text(alt_tsv) as fh:
        for ln in fh:
            t = ln.strip()
            if not t:
                continue
            seqid, strand, kind, s_s, e_s = t.split("\t")
            heldout_alt.add((seqid, strand, kind, int(s_s), int(e_s)))

    all_wg_sites = rep_sites | heldout_alt
    pred05_wg_set: set[tuple[str, str, str, int, int]] = set()
    pred05_ig_set: set[tuple[str, str, str, int, int]] = set()

    seen05: dict[tuple[str, str, str, int, int], float] = {}
    with open_text(pred_bed) as fh:
        for ln in fh:
            if not ln or ln[0] == "#":
                continue
            c = ln.rstrip("\r\n").split("\t")
            if len(c) < 6:
                continue
            seqid, bs_s, be_s, kind, sc_s, strand = c[:6]
            if kind not in ("donor", "acceptor") or strand not in ("+", "-"):
                continue
            sc = float(sc_s)
            if sc < 0.5:
                continue
            key = (seqid, strand, kind, int(bs_s) + 1, int(be_s))
            if sc > seen05.get(key, -1.0):
                seen05[key] = sc

    for key in seen05:
        seqid, strand, _, s, e = key
        pred05_wg_set.add(key)
        if inside_merged(gene_idx, seqid, strand, s, e):
            pred05_ig_set.add(key)

    del seen05

    tp05 = len(pred05_wg_set & all_wg_sites)
    wg_op05 = [
        round(tp05 / len(all_wg_sites), 5) if all_wg_sites else 0.0,
        round(tp05 / len(pred05_wg_set), 5) if pred05_wg_set else 0.0,
    ]

    b_counts = {}
    decomp6 = {}
    pred05_wg = {"donor": 0, "acceptor": 0}
    for kind in ("donor", "acceptor"):
        r_wg = {k for k in rep_sites if k[2] == kind}
        p_wg = {k for k in pred05_wg_set if k[2] == kind}
        pred05_wg[kind] = len(p_wg)
        shared_wg = r_wg & p_wg
        rep_only_wg = r_wg - p_wg
        surf_only_wg = p_wg - r_wg
        b_counts[kind] = {
            "shared": len(shared_wg),
            "rep_only": len(rep_only_wg),
            "surf_only": len(surf_only_wg),
        }

        p_ig = {k for k in pred05_ig_set if k[2] == kind}
        surf_only_ig = p_ig - r_wg
        ex_gain = sum(1 for k in surf_only_ig if overlaps_merged(exon_idx, k[0], k[1], k[3], k[4]))
        decomp6[kind] = {
            "intron_gain": len(surf_only_ig) - ex_gain,
            "exon_gain": ex_gain,
            "loss": len(rep_only_wg),
        }

    sp_row = next(r for r in SPECIES_PHYLO if r[1] == code)
    stats = {
        "phylo_idx": sp_row[0],
        "code": code,
        "sci_name": sp_row[2],
        "short_label": sp_row[3],
        "kingdom": sp_row[4],
        "clade": sp_row[5],
        "accession": sp_row[6],
        "genome_bp": prep["genome_bp"],
        "n_rep_genes": prep["n_rep_genes"],
        "rep_donors": prep["rep_donors"],
        "rep_acceptors": prep["rep_acceptors"],
        "all_wg_sites": len(all_wg_sites),
        "tp05_all": tp05,
        "train_wall_sec": round(train_wall, 3),
        "pred_wall_sec": round(pred_wall, 3),
        "pred_wg_donors": pred05_wg["donor"],
        "pred_wg_acceptors": pred05_wg["acceptor"],
        "panel_b": b_counts,
        "panel_d_6way": decomp6,
        "wg_op05": wg_op05,
    }
    (out_dir / f"{code}.stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"DONE eval_sp {code}: train={train_wall:.1f}s pred={pred_wall:.1f}s", flush=True)

class PhyloNode:
    def __init__(self, name: str = "", children: list[PhyloNode] | None = None):
        self.name = name
        self.children = children or []
        self.theta = 0.0
        self.height = 0
        self.radius = 0.0

def parse_newick(s: str) -> PhyloNode:
    tokens = re.findall(r"\(|\)|,|[^(),;]+", s)
    pos = 0

    def _parse() -> PhyloNode:
        nonlocal pos
        if tokens[pos] == "(":
            pos += 1
            kids = [_parse()]
            while tokens[pos] == ",":
                pos += 1
                kids.append(_parse())
            assert tokens[pos] == ")"
            pos += 1
            nm = ""
            if pos < len(tokens) and tokens[pos] not in ("(", ")", ","):
                nm = tokens[pos]
                pos += 1
            return PhyloNode(nm, kids)
        nm = tokens[pos]
        pos += 1
        return PhyloNode(nm)

    return _parse()

def assign_phylo_coords(
    root_node: PhyloNode, leaf_thetas: dict[str, float],
    r_root: float = 0.050, r_tip: float = 0.404,
) -> None:
    def _post(n: PhyloNode) -> None:
        if not n.children:
            n.theta = leaf_thetas[n.name]
            n.height = 0
            return
        for ch in n.children:
            _post(ch)
        n.theta = 0.5 * (n.children[0].theta + n.children[-1].theta)
        n.height = 1 + max(ch.height for ch in n.children)

    _post(root_node)

    def _pre(n: PhyloNode, r_curr: float) -> None:
        n.radius = r_curr
        for ch in n.children:
            if not ch.children:
                ch.radius = r_tip
            else:
                r_next = r_curr + (r_tip - r_curr) / (ch.height + 1.0)
                _pre(ch, r_next)

    _pre(root_node, r_root)

def cmd_plot(root: Path, out_svg: Path) -> None:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon

    EDGE = "#000000"
    LW = 0.5
    FS = 6.0

    plt.rcParams.update({
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": FS,
        "axes.labelsize": FS,
        "xtick.labelsize": FS,
        "ytick.labelsize": FS,
        "legend.fontsize": FS,
        "axes.linewidth": LW,
        "lines.linewidth": LW,
        "patch.linewidth": LW,
        "xtick.major.width": LW,
        "ytick.major.width": LW,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
    })

    ORANGE = "#de600f"
    ORANGE_LT = "#f5b88e"
    COL_PLANT = "#3b8c5a"
    COL_ANIMAL = "#486b94"
    NAVY = "#2b4c7e"
    STEEL = "#7ba0c7"
    RING_GENOME = "#58616b"
    RING_GENES = "#a3acb6"
    COL_REFON = "#dfe3e8"
    MAGENTA = "#d5206d"
    LEG = dict(frameon=False, fontsize=FS, columnspacing=0.75, handletextpad=0.35, handlelength=1.0)

    def style(ax) -> None:
        ax.tick_params(labelsize=FS, width=LW, length=2.5, color=EDGE, labelcolor=EDGE)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(EDGE)
            ax.spines[sp].set_linewidth(LW)

    stats_by_code: dict[str, dict] = {}
    site_totals: dict[str, tuple[int, int, int, int, int]] = {}
    csv_in = root if root.is_file() else (root / "figure4-atlas_results.csv")
    if csv_in.exists() and not (root / "results").is_dir():
        with open(csv_in, encoding="utf-8") as cf:
            for r in csv.DictReader(cf):
                code = r["code"]
                n_rep = int(r["rep_donors"]) + int(r["rep_acceptors"])
                tp_rep = int(r["tp05_rep"])
                n_all = int(r["all_wg_sites"])
                tp_all = int(r["tp05_all"])
                n_pred = int(r["pred_wg_donors"]) + int(r["pred_wg_acceptors"])
                site_totals[code] = (n_rep, tp_rep, n_all, tp_all, n_pred)
                stats_by_code[code] = {
                    "phylo_idx": int(r["phylo_idx"]),
                    "code": code,
                    "sci_name": r["sci_name"],
                    "short_label": r["short_label"],
                    "kingdom": r["kingdom"],
                    "clade": r["clade"],
                    "accession": r["accession"],
                    "genome_bp": int(r["genome_bp"]),
                    "n_rep_genes": int(r["n_rep_genes"]),
                    "rep_donors": int(r["rep_donors"]),
                    "rep_acceptors": int(r["rep_acceptors"]),
                    "pred_wg_donors": int(r["pred_wg_donors"]),
                    "pred_wg_acceptors": int(r["pred_wg_acceptors"]),
                    "train_wall_sec": float(r["train_wall_sec"]),
                    "pred_wall_sec": float(r["pred_wall_sec"]),
                    "panel_b": {
                        "donor": {"shared": int(r["d_shared"]), "rep_only": int(r["d_rep_only"]), "surf_only": int(r["d_surf_only"])},
                        "acceptor": {"shared": int(r["a_shared"]), "rep_only": int(r["a_rep_only"]), "surf_only": int(r["a_surf_only"])},
                    },
                    "panel_d_6way": {
                        "donor": {"intron_gain": int(r["d_intron_gain"]), "exon_gain": int(r["d_exon_gain"]), "loss": int(r["d_loss"])},
                        "acceptor": {"intron_gain": int(r["a_intron_gain"]), "exon_gain": int(r["a_exon_gain"]), "loss": int(r["a_loss"])},
                    },
                }
        ordered_stats = [stats_by_code[r[1]] for r in SPECIES_PHYLO]
    else:
        for row in SPECIES_PHYLO:
            code = row[1]
            sp_json = root / "results" / code / f"{code}.stats.json"
            if not sp_json.exists():
                raise FileNotFoundError(f"Missing species stats: {sp_json}")
            stats_by_code[code] = json.loads(sp_json.read_text(encoding="utf-8"))

        ordered_stats = [stats_by_code[r[1]] for r in SPECIES_PHYLO]

        def resolve_site_totals(st: dict) -> tuple[int, int, int, int, int]:
            code = st["code"]
            n_rep = int(st["rep_donors"] + st["rep_acceptors"])
            tp_rep = int(st["panel_b"]["donor"]["shared"] + st["panel_b"]["acceptor"]["shared"])
            n_pred = int(st["pred_wg_donors"] + st["pred_wg_acceptors"])
            if "all_wg_sites" in st and "tp05_all" in st:
                return n_rep, tp_rep, int(st["all_wg_sites"]), int(st["tp05_all"]), n_pred
            ha = st.get("heldout_alt") or {}
            if "donors" in ha and "hit05_donors" in ha:
                n_all = n_rep + int(ha["donors"] + ha["acceptors"])
                tp_all = tp_rep + int(ha["hit05_donors"] + ha["hit05_acceptors"])
                return n_rep, tp_rep, n_all, tp_all, n_pred
            alt_p = root / "results" / code / f"{code}.heldout_alt_sites.tsv.gz"
            n_alt = 0
            if alt_p.exists():
                with open_text(alt_p) as af:
                    n_alt = sum(1 for ln in af if ln.strip())
            op = st.get("wg_op05") or ((ha.get("wg_all_pr") or {}).get("op05")) or [0.0, 0.0]
            tp_all = int(round(float(op[1]) * n_pred))
            return n_rep, tp_rep, n_rep + n_alt, tp_all, n_pred

        site_totals = {st["code"]: resolve_site_totals(st) for st in ordered_stats}

        pd_dir = root / "plots_data"
        pd_dir.mkdir(parents=True, exist_ok=True)
        summary_csv = pd_dir / "figure4-atlas_results.csv"
        with open(summary_csv, "wt", encoding="utf-8", newline="\n") as sf:
            cols = [
                "phylo_idx", "code", "sci_name", "short_label", "kingdom", "clade", "accession",
                "genome_bp", "n_rep_genes", "rep_donors", "rep_acceptors",
                "all_wg_sites", "tp05_rep", "tp05_all",
                "pred_wg_donors", "pred_wg_acceptors",
                "train_wall_sec", "pred_wall_sec",
                "d_shared", "d_rep_only", "d_surf_only",
                "a_shared", "a_rep_only", "a_surf_only",
                "d_intron_gain", "d_exon_gain", "d_loss",
                "a_intron_gain", "a_exon_gain", "a_loss",
                "wg_rep_rec05", "wg_rep_prec05", "wg_all_rec05", "wg_all_prec05",
            ]
            w = csv.writer(sf)
            w.writerow(cols)
            for st in ordered_stats:
                pb, p6 = st["panel_b"], st["panel_d_6way"]
                n_rep, tp_rep, n_all, tp_all, n_pred = site_totals[st["code"]]
                w.writerow([
                    st["phylo_idx"], st["code"], st["sci_name"], st["short_label"], st["kingdom"], st["clade"], st["accession"],
                    st["genome_bp"], st["n_rep_genes"], st["rep_donors"], st["rep_acceptors"],
                    n_all, tp_rep, tp_all,
                    st["pred_wg_donors"], st["pred_wg_acceptors"],
                    st["train_wall_sec"], st["pred_wall_sec"],
                    pb["donor"]["shared"], pb["donor"]["rep_only"], pb["donor"]["surf_only"],
                    pb["acceptor"]["shared"], pb["acceptor"]["rep_only"], pb["acceptor"]["surf_only"],
                    p6["donor"]["intron_gain"], p6["donor"]["exon_gain"], p6["donor"]["loss"],
                    p6["acceptor"]["intron_gain"], p6["acceptor"]["exon_gain"], p6["acceptor"]["loss"],
                    round(tp_rep / max(1, n_rep), 5), round(tp_rep / max(1, n_pred), 5),
                    round(tp_all / max(1, n_all), 5), round(tp_all / max(1, n_pred), 5),
                ])

    fig = plt.figure(figsize=(8.3, 8.2))
    gs = GridSpec(
        3, 3, figure=fig,
        height_ratios=[1.00, 1.00, 1.00],
        width_ratios=[0.88, 0.88, 1.14],
        wspace=0.26, hspace=0.50,
    )

    ax_semi = fig.add_subplot(gs[0:3, 0:2])
    pos_s = ax_semi.get_position()
    ax_semi.set_position([pos_s.x0 - 0.025, pos_s.y0 - 0.045, pos_s.width + 0.020, pos_s.height + 0.095])
    ax_semi.set_aspect("equal")
    ax_semi.axis("off")

    plant_angles = np.deg2rad(np.linspace(84.0, 7.6, 20))
    animal_angles = np.deg2rad(np.linspace(-7.6, -84.0, 20))
    thetas = np.concatenate([plant_angles, animal_angles])
    slot_rad = np.deg2rad((84.0 - 7.6) / 19.0)

    R_ROOT, R_TIP = 0.050, 0.404
    leaf_theta_map = {st["code"]: float(thetas[i]) for i, st in enumerate(ordered_stats)}
    tree_root = parse_newick(PHYLO_NEWICK)
    assign_phylo_coords(tree_root, leaf_theta_map, r_root=R_ROOT, r_tip=R_TIP)

    def draw_tree(n: PhyloNode) -> None:
        if not n.children:
            return
        rn = n.radius
        t_lo = min(ch.theta for ch in n.children)
        t_hi = max(ch.theta for ch in n.children)
        arc_t = np.linspace(t_lo, t_hi, 64)
        ax_semi.plot(rn * np.cos(arc_t), rn * np.sin(arc_t), color=EDGE, lw=LW, solid_capstyle="round", zorder=2)
        for ch in n.children:
            rc = ch.radius
            ax_semi.plot(
                [rn * math.cos(ch.theta), rc * math.cos(ch.theta)],
                [rn * math.sin(ch.theta), rc * math.sin(ch.theta)],
                color=EDGE, lw=LW, solid_capstyle="round", zorder=2,
            )
            draw_tree(ch)

    draw_tree(tree_root)
    ax_semi.plot([0.015, R_ROOT], [0.0, 0.0], color=EDGE, lw=LW, solid_capstyle="round", zorder=2)
    ax_semi.text(-0.018, 0.21, "Plant", rotation=90, ha="center", va="center", fontsize=FS, fontweight="normal", color=EDGE)
    ax_semi.text(-0.018, -0.21, "Animal", rotation=90, ha="center", va="center", fontsize=FS, fontweight="normal", color=EDGE)

    def add_wedge(
        theta_c: float, width_rad: float, r0: float, r1: float,
        fc: str, z: int = 3,
    ) -> None:
        if r1 <= r0 + 1e-5:
            return
        ts = np.linspace(theta_c - 0.5 * width_rad, theta_c + 0.5 * width_rad, 12)
        xs = np.concatenate([r0 * np.cos(ts), r1 * np.cos(ts[::-1])])
        ys = np.concatenate([r0 * np.sin(ts), r1 * np.sin(ts[::-1])])
        ax_semi.add_patch(Polygon(np.column_stack([xs, ys]), closed=True, facecolor=fc, edgecolor=EDGE, lw=LW, zorder=z))

    def draw_ring_baseline(r0: float) -> None:
        for side_lo, side_hi in ((np.deg2rad(5.6), np.deg2rad(86.0)), (np.deg2rad(-86.0), np.deg2rad(-5.6))):
            ts = np.linspace(side_lo, side_hi, 140)
            ax_semi.plot(r0 * np.cos(ts), r0 * np.sin(ts), color=EDGE, lw=LW, zorder=1)

    R1 = (0.425, 0.485)
    R2 = (0.510, 0.570)
    R3 = (0.595, 0.655)
    R4 = (0.680, 0.740)
    R5 = (0.765, 0.962)

    for rb in (R1, R2, R3, R4, R5):
        draw_ring_baseline(rb[0])

    g_log_lo, g_log_hi = math.log10(1.0e7), math.log10(3.5e9)
    max_genes = max(56000.0, max(st["n_rep_genes"] for st in ordered_stats) * 1.04)
    max_union_sites = max(
        500000.0,
        max(
            sum(st["panel_b"]["donor"].values()) + sum(st["panel_b"]["acceptor"].values())
            for st in ordered_stats
        ) * 1.04,
    )
    tr_log_lo, tr_log_hi = math.log10(180.0), math.log10(18.0 * 3600.0)
    pr_log_lo, pr_log_hi = math.log10(6.0), math.log10(2100.0)

    def clamp01(v: float) -> float:
        return max(0.03, min(1.0, v))

    bar_w = slot_rad * 0.76
    dr_ov = R5[1] - R5[0]
    for i, st in enumerate(ordered_stats):
        th = float(thetas[i])
        f_g = clamp01((math.log10(max(1.0, st["genome_bp"])) - g_log_lo) / (g_log_hi - g_log_lo))
        add_wedge(th, bar_w, R1[0], R1[0] + f_g * (R1[1] - R1[0]), RING_GENOME)

        f_gn = clamp01(st["n_rep_genes"] / max_genes)
        add_wedge(th, bar_w, R2[0], R2[0] + f_gn * (R2[1] - R2[0]), RING_GENES)

        f_tr = clamp01((math.log10(max(1.0, st["train_wall_sec"])) - tr_log_lo) / (tr_log_hi - tr_log_lo))
        add_wedge(th, bar_w, R3[0], R3[0] + f_tr * (R3[1] - R3[0]), NAVY)

        f_pr = clamp01((math.log10(max(0.5, st["pred_wall_sec"])) - pr_log_lo) / (pr_log_hi - pr_log_lo))
        add_wedge(th, bar_w, R4[0], R4[0] + f_pr * (R4[1] - R4[0]), STEEL)

        pb_d = st["panel_b"]["donor"]
        pb_a = st["panel_b"]["acceptor"]
        sh_v = float(pb_d["shared"] + pb_a["shared"])
        so_v = float(pb_d["surf_only"] + pb_a["surf_only"])
        ro_v = float(pb_d["rep_only"] + pb_a["rep_only"])
        r_a = R5[0] + (sh_v / max_union_sites) * dr_ov
        r_b = r_a + (so_v / max_union_sites) * dr_ov
        r_c = min(R5[1], r_b + (ro_v / max_union_sites) * dr_ov)
        add_wedge(th, bar_w, R5[0], r_a, ORANGE)
        add_wedge(th, bar_w, r_a, r_b, ORANGE_LT)
        add_wedge(th, bar_w, r_b, r_c, COL_REFON)

        deg = math.degrees(th)
        r_lbl = 0.980
        lx, ly = r_lbl * math.cos(th), r_lbl * math.sin(th)
        ax_semi.text(
            lx, ly, st["short_label"],
            rotation=deg, rotation_mode="anchor",
            ha="left", va="center",
            fontsize=FS, fontstyle="italic", fontweight="normal", color=EDGE,
        )

    ring_scales = [
        (R1, "10M", "3.5G", True),
        (R2, "0", f"{int(round(max_genes / 1000.0))}k", True),
        (R3, "3m", "18h", True),
        (R4, "6s", "35m", True),
        (R5, "0", f"{int(round(max_union_sites / 1000.0))}k", False),
    ]
    for (r0, r1), lo_txt, hi_txt, centered in ring_scales:
        ax_semi.plot([r0, r1], [0.0, 0.0], color=EDGE, lw=LW, zorder=4)
        ax_semi.plot([r0, r0], [-0.006, 0.006], color=EDGE, lw=LW, zorder=4)
        ax_semi.plot([r1, r1], [-0.006, 0.006], color=EDGE, lw=LW, zorder=4)
        if centered:
            xm = 0.5 * (r0 + r1)
            ax_semi.text(xm, -0.011, lo_txt, ha="center", va="top", fontsize=FS, color=EDGE)
            ax_semi.text(xm, 0.011, hi_txt, ha="center", va="bottom", fontsize=FS, color=EDGE)
        else:
            ax_semi.text(r0 + 0.004, -0.011, lo_txt, ha="left", va="top", fontsize=FS, color=EDGE)
            ax_semi.text(r1, 0.011, hi_txt, ha="right", va="bottom", fontsize=FS, color=EDGE)

    ax_semi.set_xlim(-0.04, 1.26)
    ax_semi.set_ylim(-1.21, 1.22)

    semi_handles = [
        Patch(facecolor=RING_GENOME, edgecolor=EDGE, lw=LW, label="Genome size (bp, log)"),
        Patch(facecolor=RING_GENES, edgecolor=EDGE, lw=LW, label="Representative genes"),
        Patch(facecolor=NAVY, edgecolor=EDGE, lw=LW, label="Train time (log)"),
        Patch(facecolor=STEEL, edgecolor=EDGE, lw=LW, label="Predict time (log)"),
        Patch(facecolor=ORANGE, edgecolor=EDGE, lw=LW, label="Representative and Surf"),
        Patch(facecolor=ORANGE_LT, edgecolor=EDGE, lw=LW, label="Surf-only"),
        Patch(facecolor=COL_REFON, edgecolor=EDGE, lw=LW, label="Representative-only"),
    ]
    ax_semi.legend(
        handles=semi_handles,
        loc="upper left",
        bbox_to_anchor=(0.80, 1.21),
        bbox_transform=ax_semi.transData,
        ncol=1,
        borderaxespad=0.0,
        labelspacing=0.36,
        **LEG,
    )

    ax_c = fig.add_subplot(gs[0, 2])
    rg = np.linspace(0.01, 1.0, 400)
    for f1_iso in (0.2, 0.4, 0.6, 0.8, 0.9):
        m = 2.0 * rg - f1_iso > 0
        p_iso = (f1_iso * rg[m]) / (2.0 * rg[m] - f1_iso)
        v = (p_iso >= 0.0) & (p_iso <= 1.02)
        ax_c.plot(rg[m][v], p_iso[v], color=EDGE, alpha=0.18, ls="--", lw=LW, zorder=1)

    COL_OTHER = "#bfc5cc"
    hi_pr_colors = [("At", ORANGE), ("Hs", MAGENTA)]
    hi_codes = {c for c, _ in hi_pr_colors}

    other_all_pts, other_rep_pts = [], []
    for st in ordered_stats:
        code = st["code"]
        if code in hi_codes:
            continue
        n_rep, tp_rep, n_all, tp_all, n_pred = site_totals[code]
        if n_all > 0 and n_pred > 0:
            other_all_pts.append([tp_all / n_all, tp_all / n_pred])
        if n_rep > 0 and n_pred > 0:
            other_rep_pts.append([tp_rep / n_rep, tp_rep / n_pred])

    if other_rep_pts:
        arr = np.array(other_rep_pts)
        ax_c.scatter(arr[:, 0], arr[:, 1], s=17, marker="^", facecolor=COL_OTHER, edgecolor=EDGE, lw=LW, alpha=0.88, zorder=2)
    if other_all_pts:
        arr = np.array(other_all_pts)
        ax_c.scatter(arr[:, 0], arr[:, 1], s=17, marker="o", facecolor=COL_OTHER, edgecolor=EDGE, lw=LW, alpha=0.88, zorder=2)

    for c_code, c_col in hi_pr_colors:
        if c_code not in site_totals:
            continue
        n_rep, tp_rep, n_all, tp_all, n_pred = site_totals[c_code]
        if n_rep > 0 and n_pred > 0:
            ax_c.scatter([tp_rep / n_rep], [tp_rep / n_pred], s=25, marker="^", color=c_col, edgecolors=EDGE, lw=LW, zorder=4)
        if n_all > 0 and n_pred > 0:
            ax_c.scatter([tp_all / n_all], [tp_all / n_pred], s=24, marker="o", color=c_col, edgecolors=EDGE, lw=LW, zorder=4)

    scatter_handles = [
        Patch(facecolor=ORANGE, edgecolor=EDGE, lw=LW, label="At"),
        Patch(facecolor=MAGENTA, edgecolor=EDGE, lw=LW, label="Hs"),
        Patch(facecolor=COL_OTHER, edgecolor=EDGE, lw=LW, label="Others"),
        Line2D([0], [0], color="none", marker="o", mfc="white", mec=EDGE, mew=LW, ms=4.2, label="Representative and alt"),
        Line2D([0], [0], color="none", marker="^", mfc="white", mec=EDGE, mew=LW, ms=4.4, label="Representative"),
    ]

    ax_c.set(
        xlim=(0.0, 1.02), ylim=(0.0, 1.02),
        xticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        xlabel="Recall", ylabel="Precision",
        box_aspect=1.0,
    )
    ax_c.xaxis.label.set_size(FS)
    ax_c.yaxis.label.set_size(FS)
    style(ax_c)
    ax_c.legend(
        handles=scatter_handles, loc="upper center", bbox_to_anchor=(0.5, 1.26),
        ncol=3, **{**LEG, "columnspacing": 0.55},
    )

    ax_d = fig.add_subplot(gs[1, 2])
    cats6 = [
        ("acceptor", "intron_gain", "3'SS\nintron"),
        ("acceptor", "exon_gain", "3'SS\nexon"),
        ("acceptor", "loss", "3'SS\nloss"),
        ("donor", "intron_gain", "5'SS\nintron"),
        ("donor", "exon_gain", "5'SS\nexon"),
        ("donor", "loss", "5'SS\nloss"),
    ]

    def sp_6pct(st: dict) -> list[float]:
        p6 = st["panel_d_6way"]
        vals = [float(p6[kd][sub]) for kd, sub, _ in cats6]
        tot = max(1.0, sum(vals))
        return [100.0 * v / tot for v in vals]

    def mwu_pvalue(x_vals: np.ndarray, y_vals: np.ndarray) -> float:
        n1, n2 = len(x_vals), len(y_vals)
        if n1 == 0 or n2 == 0:
            return 1.0
        comb = sorted([(float(v), 0) for v in x_vals] + [(float(v), 1) for v in y_vals], key=lambda t: t[0])
        n = n1 + n2
        r1 = 0.0
        tie_sum = 0.0
        idx_c = 0
        while idx_c < n:
            j = idx_c + 1
            while j < n and comb[j][0] == comb[idx_c][0]:
                j += 1
            avg_r = 0.5 * (idx_c + 1 + j)
            t_cnt = j - idx_c
            tie_sum += t_cnt * (t_cnt * t_cnt - 1)
            for k in range(idx_c, j):
                if comb[k][1] == 0:
                    r1 += avg_r
            idx_c = j
        u1 = r1 - n1 * (n1 + 1) / 2.0
        mu = n1 * n2 / 2.0
        var = (n1 * n2 / 12.0) * ((n + 1.0) - tie_sum / max(1.0, n * (n - 1.0)))
        if var <= 0.0:
            return 1.0
        z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
        return min(1.0, math.erfc(max(0.0, z) / math.sqrt(2.0)))

    def p_to_star(pv: float) -> str:
        if pv < 0.001:
            return "***"
        if pv < 0.01:
            return "**"
        if pv < 0.05:
            return "*"
        return "ns"

    pl_mat = np.array([sp_6pct(s) for s in ordered_stats if s["kingdom"] == "Plant"])
    an_mat = np.array([sp_6pct(s) for s in ordered_stats if s["kingdom"] == "Animal"])

    xd = np.arange(len(cats6))
    dw = 0.35
    rng = np.random.default_rng(42)

    for off, mat, col in ((-dw / 2, pl_mat, COL_PLANT), (dw / 2, an_mat, COL_ANIMAL)):
        means = mat.mean(axis=0)
        sds = mat.std(axis=0)
        ax_d.bar(xd + off, means, width=dw, color=col, alpha=0.88, edgecolor=EDGE, lw=LW, zorder=2)
        ax_d.errorbar(xd + off, means, yerr=sds, fmt="none", ecolor=EDGE, elinewidth=LW, capthick=LW, capsize=1.8, zorder=4)
        for ci in range(len(cats6)):
            jit = rng.uniform(-0.08, 0.08, size=mat.shape[0])
            ax_d.scatter(
                np.full(mat.shape[0], xd[ci] + off) + jit,
                mat[:, ci],
                s=6, color="white", edgecolors=EDGE, lw=LW, alpha=0.88, zorder=3,
            )

    y_peak = max(45.0, float(max(pl_mat.max(), an_mat.max())))
    for ci in range(len(cats6)):
        pv = mwu_pvalue(pl_mat[:, ci], an_mat[:, ci])
        col_top = max(
            float(pl_mat[:, ci].max()),
            float(an_mat[:, ci].max()),
            float(pl_mat[:, ci].mean() + pl_mat[:, ci].std()),
            float(an_mat[:, ci].mean() + an_mat[:, ci].std()),
        )
        yb = col_top + 0.045 * y_peak
        yt = yb + 0.025 * y_peak
        x1, x2 = xd[ci] - dw / 2, xd[ci] + dw / 2
        ax_d.plot([x1, x1, x2, x2], [yb, yt, yt, yb], color=EDGE, lw=LW, zorder=4)
        ax_d.text(xd[ci], yt + 0.012 * y_peak, p_to_star(pv), ha="center", va="bottom", fontsize=FS, color=EDGE)

    ax_d.axvline(2.5, color=EDGE, alpha=0.30, ls=":", lw=LW, zorder=1)
    ax_d.set_xticks(xd, [lbl for _, _, lbl in cats6], fontsize=FS)
    ax_d.set_xlim(-0.55, len(cats6) - 0.45)
    ax_d.set_ylabel("Non-identical sites with\nrepresentative reference (%)", fontsize=FS)
    ax_d.set_ylim(0, y_peak * 1.24)
    ax_d.grid(axis="y", color=EDGE, alpha=0.14, ls="--", lw=LW, zorder=0)
    ax_d.set_axisbelow(True)
    style(ax_d)
    ax_d.legend(
        handles=[
            Patch(facecolor=COL_PLANT, alpha=0.88, edgecolor=EDGE, lw=LW, label="Plant (n=20)"),
            Patch(facecolor=COL_ANIMAL, alpha=0.88, edgecolor=EDGE, lw=LW, label="Animal (n=20)"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=2, **LEG,
    )

    ax_e = fig.add_subplot(gs[2, 2])
    pg_other_all, pg_other_rep = [], []
    max_pg = 1.0
    for st in ordered_stats:
        code = st["code"]
        ng = max(1, int(st["n_rep_genes"]))
        n_rep, tp_rep, n_all, tp_all, _ = site_totals[code]
        xa, ya = n_all / ng, tp_all / ng
        xr, yr = n_rep / ng, tp_rep / ng
        max_pg = max(max_pg, xa, xr, ya, yr)
        if code not in hi_codes:
            pg_other_all.append([xa, ya])
            pg_other_rep.append([xr, yr])

    lim_pg = float(math.ceil(max_pg * 1.08 / 2.0) * 2.0)
    ax_e.plot([0.0, lim_pg], [0.0, lim_pg], color=EDGE, alpha=0.18, ls="--", lw=LW, zorder=1)

    if pg_other_rep:
        arr = np.array(pg_other_rep)
        ax_e.scatter(arr[:, 0], arr[:, 1], s=17, marker="^", facecolor=COL_OTHER, edgecolor=EDGE, lw=LW, alpha=0.88, zorder=2)
    if pg_other_all:
        arr = np.array(pg_other_all)
        ax_e.scatter(arr[:, 0], arr[:, 1], s=17, marker="o", facecolor=COL_OTHER, edgecolor=EDGE, lw=LW, alpha=0.88, zorder=2)

    for c_code, c_col in hi_pr_colors:
        st = stats_by_code.get(c_code)
        if not st:
            continue
        ng = max(1, int(st["n_rep_genes"]))
        n_rep, tp_rep, n_all, tp_all, _ = site_totals[c_code]
        ax_e.scatter([n_rep / ng], [tp_rep / ng], s=25, marker="^", color=c_col, edgecolors=EDGE, lw=LW, zorder=4)
        ax_e.scatter([n_all / ng], [tp_all / ng], s=24, marker="o", color=c_col, edgecolors=EDGE, lw=LW, zorder=4)

    step_pg = 4.0 if lim_pg >= 14.0 else 2.0
    ticks_pg = list(np.arange(0.0, lim_pg + 0.01, step_pg))
    ax_e.set(
        xlim=(0.0, lim_pg), ylim=(0.0, lim_pg),
        xticks=ticks_pg, yticks=ticks_pg,
        xlabel="Annotated splice sites per gene",
        ylabel="Matched splice sites per gene",
        box_aspect=1.0,
    )
    ax_e.xaxis.label.set_size(FS)
    ax_e.yaxis.label.set_size(FS)
    style(ax_e)
    ax_e.legend(
        handles=scatter_handles, loc="upper center", bbox_to_anchor=(0.5, 1.26),
        ncol=3, **{**LEG, "columnspacing": 0.55},
    )

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, bbox_inches="tight")
    svg_txt = out_svg.read_text(encoding="utf-8")
    svg_txt = re.sub(r"<clipPath\b[^>]*>.*?</clipPath>", "", svg_txt, flags=re.S)
    svg_txt = re.sub(r'\s*clip-path="url\(#[^)]+\)"', "", svg_txt)
    out_svg.write_text(svg_txt, encoding="utf-8")
    fig.savefig(out_svg.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_svg} and {out_svg.with_suffix('.png')}", flush=True)

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "manifest":
        cmd_manifest(Path(sys.argv[2]))
    elif cmd == "prep_rep":
        cmd_prep_rep(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))
    elif cmd == "eval_sp":
        cmd_eval_sp(sys.argv[2], Path(sys.argv[-1]))
    elif cmd == "plot":
        cmd_plot(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit(f"Unknown subcommand: {cmd}")
PYEOF
chmod +x "$ROOT/scripts/fig4_atlas.py"

python3 "$ROOT/scripts/fig4_atlas.py" manifest "$ROOT/data/manifest_40sp.tsv"

cat > "$ROOT/pbs/f4_01_species_array.pbs" <<PBSEOF
#!/usr/bin/env bash
#PBS -N f4_atlas_sp
#PBS -q workq
#PBS -J 1-40
#PBS -l select=1:ncpus=64:mem=32gb
#PBS -l walltime=48:00:00
#PBS -j oe
#PBS -o ${ROOT}/logs/

set -euo pipefail
ROOT="${ROOT}"
BENCH_DIR="${BENCH_DIR}"
cd "\$ROOT"
export TMPDIR="\$ROOT/.tmp"
export UV_CACHE_DIR="\$ROOT/.uv_cache"
export RAYON_NUM_THREADS=64
export OMP_NUM_THREADS=64
export PATH="/home/hyunsu.lim/.local/bin:/opt/bioapps/bin:\$PATH"

SURF="\$ROOT/surf/target/release/surf"
TIME_BIN="\$ROOT/time"
TASK_ID="\${PBS_ARRAY_INDEX}"

LINE=\$(awk -F"\t" -v id="\$TASK_ID" '\$1==id {print; exit}' "\$ROOT/data/manifest_40sp.tsv")
IFS=\$'\t' read -r _ PIDX CODE SCI SHORT KING CLADE ACC EST_MB FA_URL GFF_URL LFA LGFF <<< "\$LINE"

SP_DATA="\$ROOT/data/\${CODE}"
SP_RES="\$ROOT/results/\${CODE}"
mkdir -p "\$SP_DATA" "\$SP_RES" "\$TMPDIR"

exec > "\$ROOT/logs/sp_\$(printf '%02d' "\$TASK_ID")_\${CODE}.log" 2>&1
echo "=== [Task \$TASK_ID / Phylo \$PIDX] \$CODE (\$SCI, \$ACC) on \$(hostname) ==="

FA="\$SP_DATA/\${CODE}.fasta.gz"
GFF="\$SP_DATA/\${CODE}.gff3.gz"

fetch_gz() {
  local dst="\$1" url="\$2" hint="\$3"
  if [ -s "\$dst" ]; then
    return 0
  fi
  if [ "\$hint" != "-" ] && [ -s "\$BENCH_DIR/\$hint" ]; then
    ln -sf "\$BENCH_DIR/\$hint" "\$dst"
    return 0
  fi
  local part="\${dst}.part.\$\$"
  curl -fL --retry 8 --retry-delay 5 --retry-all-errors -A "Mozilla/5.0" "\$url" -o "\$part"
  gzip -t "\$part"
  mv -f "\$part" "\$dst"
}

fetch_gz "\$FA" "\$FA_URL" "\$LFA"
fetch_gz "\$GFF" "\$GFF_URL" "\$LGFF"

if [ ! -s "\$SP_RES/\${CODE}.prep.json" ] || [ ! -s "\$SP_RES/\${CODE}.rep.gff3" ]; then
  python3 "\$ROOT/scripts/fig4_atlas.py" prep_rep "\$CODE" "\$FA" "\$GFF" "\$SP_RES"
fi

if [ ! -s "\$SP_RES/\${CODE}.rep.model" ] || [ ! -s "\$SP_RES/\${CODE}.train.time.txt" ]; then
  "\$TIME_BIN" -v -o "\$SP_RES/\${CODE}.train.time.txt" \
    "\$SURF" --train "\$FA" -g "\$SP_RES/\${CODE}.rep.gff3" -o "\$SP_RES/\${CODE}.rep.model"
fi

if [ ! -s "\$SP_RES/\${CODE}.pred.bed.gz" ] || [ ! -s "\$SP_RES/\${CODE}.pred.time.txt" ]; then
  "\$TIME_BIN" -v -o "\$SP_RES/\${CODE}.pred.time.txt" \
    "\$SURF" "\$FA" --model "\$SP_RES/\${CODE}.rep.model" -o "\$SP_RES/\${CODE}.pred.bed.gz"
fi

if [ ! -s "\$SP_RES/\${CODE}.stats.json" ]; then
  python3 "\$ROOT/scripts/fig4_atlas.py" eval_sp "\$CODE" "\$SP_RES"
fi

echo "=== DONE \$CODE ==="
PBSEOF

cat > "$ROOT/pbs/f4_02_plot.pbs" <<PBSEOF
#!/usr/bin/env bash
#PBS -N f4_atlas_plot
#PBS -q workq
#PBS -l select=1:ncpus=8:mem=16gb
#PBS -l walltime=02:00:00
#PBS -j oe
#PBS -o ${ROOT}/logs/f4_02_plot.log

set -euo pipefail
ROOT="${ROOT}"
cd "\$ROOT"
export TMPDIR="\$ROOT/.tmp"
export UV_CACHE_DIR="\$ROOT/.uv_cache"
export PATH="/home/hyunsu.lim/.local/bin:/opt/bioapps/bin:\$PATH"

uv run --with matplotlib --with numpy python3 "\$ROOT/scripts/fig4_atlas.py" \
  plot "\$ROOT" "\$ROOT/plots_data/figure4.svg"
echo "=== DONE f4_02_plot ==="
PBSEOF

chmod +x "$ROOT/pbs/f4_01_species_array.pbs" "$ROOT/pbs/f4_02_plot.pbs"

arr_jid=$(qsub "$ROOT/pbs/f4_01_species_array.pbs")
plot_jid=$(qsub -W "depend=afterok:${arr_jid}" "$ROOT/pbs/f4_02_plot.pbs")
echo "Submitted Figure 4 Atlas PBS DAG: array=${arr_jid} -> plot=${plot_jid}"
