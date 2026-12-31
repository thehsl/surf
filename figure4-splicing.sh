#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/data1/HS/261230-figure4-splicing}"
PG_FA_DIR="${PG_FA_DIR:-/data2/250325-atog-pangenome/At-pangenome/fasta}"
PG_GFF_DIR="${PG_GFF_DIR:-/data1/250303-arabidopsis-pangenome/upload_gene_gff}"
LOCAL_1001G_VCF="${LOCAL_1001G_VCF:-/data2/gwas/LDs/1001genomes_snp-short-indel_only_ACGTN.vcf.gz}"
BENCH_DIR="${BENCH_DIR:-/data1/HS/261227-surf-figure3-bench}"

cd "$ROOT"
mkdir -p "$ROOT"/{data/{ref,ler,cvi,1001g,rnaseq/{ler,cvi}},envs,logs,pbs,scripts,models,surf_pred/{pangenome,ecotypes},align/{ler,cvi},leafcutter2/{ler_const,cvi_const},pangenome_profile/per_acc,plots_data/loci,.tmp}
export PATH="/home/hyunsu.lim/.cargo/bin:/home/hyunsu.lim/.local/bin:/opt/bioapps/bin:$PATH"

# ---------------------------------------------------------------------------
# 0. Build SURF & create conda environments (idempotent)
# ---------------------------------------------------------------------------
[ -x "$ROOT/surf/target/release/surf" ] || cargo build --release --manifest-path "$ROOT/surf/Cargo.toml"

ENV_DIR="$ROOT/envs/fig4"
if [ ! -x "$ENV_DIR/bin/leafcutter2" ] || [ ! -x "$ENV_DIR/bin/regtools" ] || [ ! -x "$ENV_DIR/bin/liftoff" ]; then
  micromamba create -y -p "$ENV_DIR" -c conda-forge -c bioconda \
    python=3.11 regtools liftoff minimap2 samtools bedtools gffread hisat2 \
    pysam numpy scipy biopython pip git
  "$ENV_DIR/bin/pip" install --no-cache-dir "git+https://github.com/leafcutter2/leafcutter2.git"
fi

DL_DIR="$ROOT/envs/dl"
if [ ! -x "$DL_DIR/bin/bcftools" ] || [ ! -x "$DL_DIR/bin/snpEff" ] || [ ! -x "$DL_DIR/bin/pigz" ] || [ ! -x "$DL_DIR/bin/prefetch" ]; then
  micromamba create -y -p "$DL_DIR" -c conda-forge -c bioconda bcftools snpeff pigz sra-tools
fi

# ---------------------------------------------------------------------------
# 1. Consolidated Python driver: gtf | pg_variants | pr | ids | overlap | natvar | plot
# ---------------------------------------------------------------------------
cat > "$ROOT/scripts/fig4.py" <<"PYEOF"
#!/usr/bin/env python3
from __future__ import annotations

import bisect, csv, gzip, json, re, subprocess, sys, tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

AT_RE = re.compile(r"AT[1-5]G\d{5}")
CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")
RC = str.maketrans("ACGTNacgtn", "TGCANtgcan")
ALIASES = {"shahdara": "sha", "est-1": "est-1", "ws-4": "ws-2"}
CHROMS = {"Chr1", "Chr2", "Chr3", "Chr4", "Chr5"}
ot = lambda p: gzip.open(p, "rt", encoding="utf-8") if str(p).endswith(".gz") else open(p, "rt", encoding="utf-8")
parse_attrs = lambda raw: {k.strip(): v.strip() for it in raw.split(";") if "=" in it for k, v in [it.split("=", 1)]}
clean_id = lambda s: s.strip().removesuffix(".Araport11.447").removeprefix("gene-").removeprefix("TAIR12_TAIR12_")


def load_fa(path: Path) -> dict[str, str]:
    seqs, cur, buf = {}, None, []
    with ot(path) as fh:
        for ln in fh:
            if ln[0] == ">":
                if cur: seqs[cur] = "".join(buf).upper()
                tok = ln[1:].split()[0]
                cur = tok if tok in CHROMS else None
                buf = []
            elif cur: buf.append(ln.strip())
    if cur: seqs[cur] = "".join(buf).upper()
    return seqs


# --- Subcommand: gtf (Liftoff GFF3 -> LeafCutter2 GTF) ---
def cmd_gtf(gff_in: Path, gtf_out: Path) -> None:
    tx_gene: dict[str, str] = {}
    with ot(gff_in) as fin, open(gtf_out, "wt", encoding="utf-8", newline="\n") as fout:
        for ln in fin:
            if ln.startswith("##FASTA"): break
            if not ln or ln[0] == "#": continue
            c = ln.rstrip("\r\n").split("\t")
            if len(c) != 9 or c[0] not in CHROMS: continue
            a = parse_attrs(c[8])
            ft = c[2]
            if ft in ("mRNA", "transcript"):
                tid = clean_id(a.get("ID", ""))
                gid = clean_id(a.get("Parent", "").split(",")[0] or tid)
                tx_gene[tid] = gid
                attr = f'gene_id "{gid}"; gene_name "{gid}"; transcript_id "{tid}"; transcript_name "{tid}"; transcript_type "protein_coding";'
                fout.write("\t".join([c[0], "Liftoff", "transcript", c[3], c[4], ".", c[6], ".", attr]) + "\n")
            elif ft in ("exon", "CDS"):
                for p in a.get("Parent", "").split(","):
                    tid = clean_id(p)
                    gid = tx_gene.get(tid, tid.split(".")[0])
                    attr = f'gene_id "{gid}"; gene_name "{gid}"; transcript_id "{tid}"; transcript_name "{tid}"; transcript_type "protein_coding";'
                    fout.write("\t".join([c[0], "Liftoff", ft, c[3], c[4], ".", c[6], c[7], attr]) + "\n")


# --- Subcommand: pg_variants (call Col-0 vs ecotype SURF gain/loss per gene) ---
def _load_genes(gff: Path) -> dict[str, tuple[str, int, int, str]]:
    out = {}
    with ot(gff) as fh:
        for ln in fh:
            if ln.startswith("##FASTA"): break
            if not ln or ln[0] == "#": continue
            c = ln.rstrip("\r\n").split("\t")
            if len(c) != 9 or c[2] != "gene" or c[0] not in CHROMS or c[6] not in ("+", "-"): continue
            a = parse_attrs(c[8])
            if a.get("extra_copy_number", "0") != "0": continue
            gid = clean_id(a.get("Name") or a.get("ID", ""))
            if AT_RE.fullmatch(gid): out[gid] = (c[0], int(c[3]), int(c[4]), c[6])
    return out


def _load_bed_by_chrom(bed: Path) -> dict[tuple[str, str, str], tuple[list[int], list[float]]]:
    tmp: dict[tuple[str, str, str], dict[int, float]] = defaultdict(dict)
    with ot(bed) as fh:
        for ln in fh:
            if not ln or ln[0] == "#": continue
            c = ln.rstrip("\r\n").split("\t")
            if len(c) >= 6 and c[0] in CHROMS:
                k, p, sc = (c[0], c[5], c[3]), int(c[1]), float(c[4])
                if sc > tmp[k].get(p, -1.0): tmp[k][p] = sc
    return {k: (sorted(d), [d[p] for p in sorted(d)]) for k, d in tmp.items()}


def _query_bed(idx, ch, st, kd, lo, hi):
    e = idx.get((ch, st, kd))
    if not e: return {}
    ps, scs = e
    i = bisect.bisect_left(ps, lo)
    j = bisect.bisect_right(ps, hi)
    return {ps[k]: scs[k] for k in range(i, j)}


def _align_map(ref_seq: str, qry_seq: str) -> tuple[dict[int, int], dict[int, int]]:
    with tempfile.NamedTemporaryFile("w", suffix=".fa") as rf, tempfile.NamedTemporaryFile("w", suffix=".fa") as qf:
        rf.write(f">r\n{ref_seq}\n"); rf.flush()
        qf.write(f">q\n{qry_seq}\n"); qf.flush()
        res = subprocess.run(["minimap2", "-x", "asm5", "-c", rf.name, qf.name], capture_output=True, text=True)
    best = None
    for ln in res.stdout.splitlines():
        c = ln.split("\t")
        if len(c) >= 12 and c[4] == "+":
            cg = next((x[5:] for x in c[12:] if x.startswith("cg:Z:")), None)
            if cg and (best is None or int(c[10]) > best[0]):
                best = (int(c[10]), int(c[7]), int(c[2]), cg)
    if not best: return {}, {}
    _, rpos, qpos, cg = best
    r2q, q2r = {}, {}
    for n_s, op in CIGAR_RE.findall(cg):
        n = int(n_s)
        if op in ("M", "=", "X"):
            for k in range(n): r2q[rpos + k] = qpos + k; q2r[qpos + k] = rpos + k
            rpos += n; qpos += n
        elif op in ("D", "N"): rpos += n
        elif op == "I": qpos += n
    return r2q, q2r


def cmd_pg_variants(root: Path, acc: str, acc_fa: Path, acc_gff: Path, acc_bed: Path) -> None:
    out_tsv = root / f"pangenome_profile/per_acc/{acc}.variants.tsv"
    if out_tsv.exists() and out_tsv.stat().st_size > 0: return
    col_fa = load_fa(root / "data/ref/Col-0.fasta")
    acc_seq = load_fa(acc_fa)
    col_genes = _load_genes(root / "data/ref/Col-0.liftoff.gff3")
    acc_genes = _load_genes(acc_gff)
    col_bed = _load_bed_by_chrom(root / "surf_pred/pangenome/Col-0.surf.bed")
    a_bed = _load_bed_by_chrom(acc_bed)
    rows = []
    for gid in sorted(set(col_genes) & set(acc_genes)):
        cc, cs, ce, cst = col_genes[gid]
        ac, as_, ae, ast = acc_genes[gid]
        if cst != ast: continue
        rseq = col_fa[cc][max(0, cs - 341):ce + 340]
        qseq = acc_seq[ac][max(0, as_ - 341):ae + 340]
        if len(rseq) > 60000 or len(qseq) > 60000: continue
        roff, qoff = max(0, cs - 341), max(0, as_ - 341)
        r2q, q2r = _align_map(rseq, qseq)
        if not r2q: continue
        for kd in ("donor", "acceptor"):
            csites = _query_bed(col_bed, cc, cst, kd, cs, ce)
            asites = _query_bed(a_bed, ac, ast, kd, as_, ae)
            for ap, asc in asites.items():
                if asc < 0.5: continue
                rp = q2r.get(ap - qoff)
                csc = csites.get(rp + roff, 0.0) if rp is not None else 0.0
                if csc < 0.1:
                    rows.append((acc, gid, "gain", kd, ac, ap, ast, f"{asc:.6f}", cc, (rp + roff) if rp is not None else -1, cst, f"{csc:.6f}"))
            for cp, csc in csites.items():
                if csc < 0.5: continue
                qp = r2q.get(cp - roff)
                asc = asites.get(qp + qoff, 0.0) if qp is not None else 0.0
                if asc < 0.1:
                    rows.append((acc, gid, "loss", kd, ac, (qp + qoff) if qp is not None else -1, ast, f"{asc:.6f}", cc, cp, cst, f"{csc:.6f}"))
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_tsv, "wt", encoding="utf-8", newline="\n") as fh:
        fh.write("accession\tgene_id\tevent\tkind\tacc_chrom\tacc_pos\tacc_strand\tacc_score\tcol_chrom\tcol_pos\tcol_strand\tcol_score\n")
        for r in rows: fh.write("\t".join(map(str, r)) + "\n")


# --- Subcommand: pr (Ler & Cvi-0 expressed-gene Precision-Recall) ---
def cmd_pr(root: Path) -> None:
    def eval_eco(bed: Path, gff: Path, jclass: Path, jcounts: Path) -> dict:
        jgene = {}
        with ot(jclass) as fh:
            idx = {h: i for i, h in enumerate(fh.readline().rstrip("\n").split("\t"))}
            for ln in fh:
                c = ln.rstrip("\n").split("\t")
                if len(c) >= 6:
                    ch, sp = c[idx["Intron_coord"]].split(":")
                    s, e = sp.split("-")
                    jgene[(ch, int(s), int(e), c[idx["Strand"]])] = c[idx["Gene_name"]]
        truth, expr = set(), set()
        with ot(jcounts) as fh:
            fh.readline()
            for ln in fh:
                c = ln.split()
                if not c: continue
                p = c[0].split(":")
                if len(p) < 4: continue
                ch, s, e, st = p[0], int(p[1]), int(p[2]), p[3].split("_")[-1]
                if st not in ("+", "-"): continue
                lk, rk = ("donor", "acceptor") if st == "+" else ("acceptor", "donor")
                truth.update(((ch, st, lk, s), (ch, st, rk, e - 2)))
                g = jgene.get((ch, s, e, st))
                if g and g != "NA": expr.add(g)
        spans = defaultdict(list)
        with ot(gff) as fh:
            for ln in fh:
                if ln.startswith("##FASTA"): break
                if not ln or ln[0] == "#": continue
                c = ln.rstrip("\r\n").split("\t")
                if len(c) != 9 or c[2] != "gene" or c[6] not in ("+", "-"): continue
                gid = next((x[5:] for x in c[8].split(";") if x.startswith("Name=")),
                           next((x[3:].split(".")[0] for x in c[8].split(";") if x.startswith("ID=")), "")).strip()
                if gid in expr: spans[(c[0], c[6])].append((int(c[3]), int(c[4])))
        iv = {}
        for k, raw in spans.items():
            m = []
            for s, e in sorted(raw):
                if m and s <= m[-1][1] + 1: m[-1] = (m[-1][0], max(m[-1][1], e))
                else: m.append((s, e))
            iv[k] = (np.array([a for a, _ in m]), np.array([b for _, b in m]))
        def inside(ch: str, st: str, pos: int) -> bool:
            e = iv.get((ch, st))
            if e is None: return False
            i = int(np.searchsorted(e[0], pos, side="right")) - 1
            return i >= 0 and pos <= int(e[1][i])
        truth_e = {k for k in truth if inside(k[0], k[1], k[3])}
        preds = {}
        with ot(bed) as fh:
            for ln in fh:
                if not ln or ln[0] == "#": continue
                c = ln.rstrip("\r\n").split("\t")
                if len(c) < 6: continue
                ch, pos, kd, sc, st = c[0], int(c[1]), c[3], float(c[4]), c[5]
                if inside(ch, st, pos):
                    k = (ch, st, kd, pos)
                    if sc > preds.get(k, -1.0): preds[k] = sc
        items = sorted(preds.items(), key=lambda kv: kv[1], reverse=True)
        sc = np.fromiter((v for _, v in items), float, len(items))
        tp = np.fromiter((1 if k in truth_e else 0 for k, _ in items), int, len(items))
        end = np.append(np.flatnonzero(np.diff(sc)), len(sc) - 1)
        rec = np.concatenate(([0.0], np.cumsum(tp)[end] / len(truth_e)))
        prec = np.concatenate(([1.0], np.cumsum(tp)[end] / (end + 1)))
        auprc = float(np.sum(np.diff(rec) * prec[1:]))
        m05 = sc >= 0.5
        tp05, n05 = int(tp[m05].sum()), int(m05.sum())
        r05, p05 = tp05 / len(truth_e), tp05 / max(1, n05)
        f1 = 2 * p05 * r05 / max(1e-12, p05 + r05)
        pick = np.unique(np.linspace(0, len(rec) - 1, min(300, len(rec)), dtype=int))
        return {"expressed_genes": len(expr), "expressed_gene": {
            "n_truth": len(truth_e), "n_pred": len(preds), "auprc": round(auprc, 5),
            "op05": [round(r05, 5), round(p05, 5), round(f1, 5)],
            "recall": [round(float(x), 5) for x in rec[pick]],
            "precision": [round(float(x), 5) for x in prec[pick]],
        }}
    out = {
        "Ler": eval_eco(root / "surf_pred/ecotypes/Ler.t001.surf.bed", root / "data/ler/Ler.liftoff.gff3_polished",
                        root / "leafcutter2/ler_const/clustering/ler_const_junction_classifications.txt",
                        root / "leafcutter2/ler_const/ler_const.junction_counts.const.gz"),
        "Cvi-0": eval_eco(root / "surf_pred/ecotypes/Cvi-0.t001.surf.bed", root / "data/cvi/Cvi-0.liftoff.gff3",
                          root / "leafcutter2/cvi_const/clustering/cvi_const_junction_classifications.txt",
                          root / "leafcutter2/cvi_const/cvi_const.junction_counts.const.gz"),
    }
    (root / "plots_data/pr_curves.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


# --- Subcommand: ids / overlap (At-pangenome <-> 1001G SnpEff HIGH) ---
def load_1001g_meta(root: Path) -> list[tuple[str, str, str]]:
    csv_p = root / "data/1001g/1001G_1135_Accessions_1135.csv"
    with open(csv_p, "rt", encoding="utf-8") as fh:
        return [(r["ID"].strip(), r["Name"].strip(), r["Admixture_Group"].strip()) for r in csv.DictReader(fh)]


def cmd_overlap(root: Path, pg_fa_dir: Path, ids_only: bool) -> None:
    meta = load_1001g_meta(root)
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    exact, normed = {n.lower(): i for i, n, _ in meta}, {norm(n): i for i, n, _ in meta}
    pg_names = sorted({p.name[:-6] for p in pg_fa_dir.glob("*.fasta") if not p.name.endswith(".fasta.1.fasta")})
    matched = {}
    for n in pg_names:
        lo = n.lower()
        if lo in exact: matched[n] = exact[lo]
        elif norm(n) in normed: matched[n] = normed[norm(n)]
        elif lo in ALIASES and ALIASES[lo] in exact: matched[n] = exact[ALIASES[lo]]
    (root / "data/1001g/matched_1001g_ids.txt").write_text("\n".join(sorted(set(matched.values()))) + "\n")
    if ids_only: return

    surf_genes, rows = set(), []
    for vf in sorted((root / "pangenome_profile/per_acc").glob("*.variants.tsv")):
        acc = vf.name.replace(".variants.tsv", "")
        if acc in ("Col-0", "Ler"): continue
        dg = ag = dl = al = 0
        with open(vf, "rt", encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if AT_RE.fullmatch(r["gene_id"].strip()): surf_genes.add(r["gene_id"].strip())
                ev, kd = r["event"], r["kind"]
                if ev == "gain" and kd == "donor": dg += 1
                elif ev == "gain" and kd == "acceptor": ag += 1
                elif ev == "loss" and kd == "donor": dl += 1
                elif ev == "loss" and kd == "acceptor": al += 1
        rows.append((acc, dg, ag, dl, al, dg + ag + dl + al))
    with open(root / "plots_data/pangenome_ecotype_gain_loss.tsv", "wt", encoding="utf-8", newline="\n") as fh:
        fh.write("accession\td_gain\ta_gain\td_loss\ta_loss\ttotal\n")
        for acc, dg, ag, dl, al, t in sorted(rows, key=lambda x: -x[5]):
            fh.write(f"{acc}\t{dg}\t{ag}\t{dl}\t{al}\t{t}\n")

    snpeff_core = set()
    with open(root / "data/1001g/1001g_splice_snpeff.vcf", "rt", encoding="utf-8") as fh:
        for ln in fh:
            if ln[0] == "#": continue
            for it in ln.rstrip("\n").split("\t")[7].split(";"):
                if it.startswith("ANN="):
                    for rec in it[4:].split(","):
                        p = rec.split("|")
                        if len(p) >= 5 and ("splice_donor_variant" in p[1] or "splice_acceptor_variant" in p[1]):
                            m = AT_RE.search(p[4]) or AT_RE.search(p[3])
                            if m: snpeff_core.add(m.group(0))
    summary = {
        "matched_1001g_accessions": len(matched),
        "venn_core_donor_acceptor": {
            "surf_only": len(surf_genes - snpeff_core),
            "snpeff_only": len(snpeff_core - surf_genes),
            "both": len(surf_genes & snpeff_core),
        },
    }
    (root / "plots_data/venn_1001g_snpeff.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


# --- Subcommand: natvar (FDM1 Chr1:5468951 TG->AG across official 1001G groups) ---
def cmd_natvar(root: Path, vcf_path: Path) -> None:
    grp = {i: g for i, _, g in load_1001g_meta(root)}
    hdr, by_g = None, defaultdict(Counter)
    with open(vcf_path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith("#CHROM"): hdr = ln.rstrip("\n").split("\t")
            elif ln[0] != "#" and hdr:
                for sid, cell in zip(hdr[9:], ln.rstrip("\n").split("\t")[9:]):
                    gt, g = cell.split(":", 1)[0], grp.get(sid)
                    if not g: continue
                    if gt in ("0|0", "0/0"): by_g[g]["ref_tg"] += 1
                    elif "1" in gt: by_g[g]["alt_ag"] += 1
    rows = sorted(by_g.items(), key=lambda kv: -(kv[1]["alt_ag"] / max(1, kv[1]["alt_ag"] + kv[1]["ref_tg"])))
    with open(root / "plots_data/fdm1_natural_variation.tsv", "wt", encoding="utf-8", newline="\n") as fh:
        fh.write("group\talt_ag\tref_tg\ttotal\n")
        for g, c in rows:
            a, r = c["alt_ag"], c["ref_tg"]
            fh.write(f"{g}\t{a}\t{r}\t{a + r}\n")


# --- Subcommand: plot (Render Figure 4: 3x3 layout, Figure 3 + figures/ legend style) ---
def cmd_plot(root: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.patches import Arc, Circle, Patch, Rectangle

    plt.rcParams.update({
        "svg.fonttype": "none", "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "axes.linewidth": 0.75, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
    })
    ORANGE, GREEN, NAVY, SLATE, SKY, EDGE = "#de600f", "#169243", "#2b4c7e", "#6c8ebf", "#339cd1", "#222222"
    LEG = dict(frameon=False, fontsize=7.6, columnspacing=0.9, handletextpad=0.35, handlelength=1.1)
    pd = root / "plots_data"

    def style(ax, sz=7.5):
        ax.tick_params(labelsize=sz, color=EDGE, labelcolor="#111111")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(EDGE)

    def load_exons(p: Path):
        return sorted((int(c[3]), int(c[4])) for ln in open(p) if ln[0] != "#"
                      for c in [ln.rstrip().split("\t")] if len(c) == 9 and c[2] == "exon" and ".1." in c[8])

    def load_juncs(p: Path, lo: int, hi: int, shift: int = 0):
        best = {}
        with open(p) as fh:
            fh.readline()
            for ln in fh:
                c = ln.split()
                if len(c) < 2: continue
                k = c[0].split(":")
                if len(k) < 4 or k[3].split("_")[-1] != "+": continue
                s, e, r = int(k[1]) + shift, int(k[2]) + shift, sum(int(x) for x in c[1:])
                if lo <= s and e <= hi and r >= 5 and (s not in best or r > best[s][2]):
                    best[s] = (s, e, r)
        return sorted(best.values())

    def load_surf(p: Path, shift: int = 0):
        return [(c[3], int(c[1]) + shift, float(c[4])) for ln in open(p) if ln[0] != "#"
                for c in [ln.rstrip().split("\t")] if len(c) >= 6]

    fig = plt.figure(figsize=(11.8, 8.8))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.05, 0.95, 1.05], width_ratios=[1.05, 1.0, 1.0], wspace=0.34, hspace=0.76)

    # Row 1 Col 1 (square): Ler & Cvi-0 PR curves
    ax = fig.add_subplot(gs[0, 0])
    rg = np.linspace(0.01, 1.0, 400)
    for f1 in (0.2, 0.4, 0.6, 0.8, 0.9):
        m = 2 * rg - f1 > 0
        p = (f1 * rg[m]) / (2 * rg[m] - f1)
        v = (p >= 0) & (p <= 1.02)
        ax.plot(rg[m][v], p[v], color="#dcdcdc", ls="--", lw=0.75, zorder=1)
    pr = json.loads((pd / "pr_curves.json").read_text())
    for eco, col, mk in (("Ler", ORANGE, "D"), ("Cvi-0", SKY, "o")):
        d = pr[eco]["expressed_gene"]
        ax.plot(d["recall"], d["precision"], color=col, lw=1.6, zorder=3)
        ax.scatter([d["op05"][0]], [d["op05"][1]], s=30, marker=mk, color=col, edgecolors=EDGE, lw=0.7, zorder=4)
    ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
           xlabel="Recall", ylabel="Precision", box_aspect=1.0)
    ax.xaxis.label.set_size(8.2); ax.yaxis.label.set_size(8.2); style(ax)
    ax.legend(handles=[
        Line2D([0], [0], color=ORANGE, lw=1.6, marker="D", mfc=ORANGE, mec=EDGE, mew=0.7, ms=5.0, label="Ler"),
        Line2D([0], [0], color=SKY, lw=1.6, marker="o", mfc=SKY, mec=EDGE, mew=0.7, ms=5.0, label="Cvi-0"),
    ], loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, **LEG)

    # Row 1 Col 2-3: Pangenome 5'SS/3'SS Gain + Loss (4 categories vs Col-0, Figure 3 palette)
    ax = fig.add_subplot(gs[0, 1:3])
    rows = list(csv.DictReader(open(pd / "pangenome_ecotype_gain_loss.tsv"), delimiter="\t"))
    x = np.arange(len(rows))
    PURPLE = "#7b4ea3"
    series = [
        ("d_gain", ORANGE, "5'SS gain"),
        ("a_gain", GREEN, "3'SS gain"),
        ("d_loss", PURPLE, "5'SS loss"),
        ("a_loss", SKY, "3'SS loss"),
    ]
    bot = np.zeros(len(rows))
    for col_key, col, _ in series:
        vals = np.array([int(r[col_key]) for r in rows]) / 1000.0
        ax.bar(x, vals, width=0.74, bottom=bot, color=col, edgecolor=EDGE, lw=0.30, zorder=2)
        bot += vals
    ax.set_xticks(x, [r["accession"] for r in rows], rotation=90, fontsize=5.2)
    ax.set_xlim(-0.8, len(rows) - 0.2)
    ax.set_ylabel("Splicing variants (×10³)", fontsize=8.2)
    ax.set_xlabel("Ecotype", fontsize=8.2, labelpad=3)
    ax.grid(axis="y", color="#e6e6e6", ls="--", lw=0.6, zorder=0); ax.set_axisbelow(True); style(ax)
    ax.legend(handles=[Patch(facecolor=c, edgecolor=EDGE, lw=0.5, label=lbl) for _, c, lbl in series],
              loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, **LEG)

    # Row 2 Col 1: Venn (SURF Pangenome vs 1001G SnpEff HIGH)
    ax = fig.add_subplot(gs[1, 0])
    v = json.loads((pd / "venn_1001g_snpeff.json").read_text())["venn_core_donor_acceptor"]
    ax.set(xlim=(-1.55, 1.40), ylim=(-1.08, 1.08), aspect="equal"); ax.axis("off")
    ax.add_patch(Circle((-0.35, 0), 0.96, facecolor=ORANGE, alpha=0.42, edgecolor=EDGE, lw=0.9))
    ax.add_patch(Circle((0.58, 0), 0.56, facecolor=SKY, alpha=0.42, edgecolor=EDGE, lw=0.9))
    for tx, val, sz in ((-0.64, v["surf_only"], 8.0), (0.31, v["both"], 7.6), (0.87, v["snpeff_only"], 7.6)):
        ax.text(tx, 0, f"{val:,}", ha="center", va="center", fontsize=sz, color="#111111")
    ax.legend(handles=[
        Patch(facecolor=ORANGE, alpha=0.42, edgecolor=EDGE, lw=0.7, label="SURF"),
        Patch(facecolor=SKY, alpha=0.42, edgecolor=EDGE, lw=0.7, label="SnpEff"),
    ], loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2, **LEG)

    # Row 3 Col 1: FDM1 1001G natural variation (official CSV Admixture_Group names)
    ax = fig.add_subplot(gs[2, 0])
    nv = list(csv.DictReader(open(pd / "fdm1_natural_variation.tsv"), delimiter="\t"))
    grps = [r["group"] for r in nv]
    ag = [100.0 * int(r["alt_ag"]) / int(r["total"]) for r in nv]
    tg = [100.0 * int(r["ref_tg"]) / int(r["total"]) for r in nv]
    y = np.arange(len(grps))
    ax.barh(y, ag, height=0.68, color=ORANGE, edgecolor=EDGE, lw=0.45, zorder=2)
    ax.barh(y, tg, left=ag, height=0.68, color=NAVY, edgecolor=EDGE, lw=0.45, zorder=2)
    ax.set_yticks(y, grps, fontsize=6.4); ax.invert_yaxis()
    ax.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100], xlabel="1001G frequency (%)")
    ax.xaxis.label.set_size(8.0)
    ax.grid(axis="x", color="#e6e6e6", ls="--", lw=0.6, zorder=0); ax.set_axisbelow(True); style(ax, 7.2)
    ax.legend(handles=[
        Patch(facecolor=ORANGE, edgecolor=EDGE, lw=0.5, label="AG"),
        Patch(facecolor=NAVY, edgecolor=EDGE, lw=0.5, label="TG"),
    ], loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, **LEG)

    # Row 2-3 Col 2-3: FDM1 (Col-0, Ler, Cvi-0) annotation + 3 RNA (black) + 3 SURF
    s_ler, s_cvi = 5471939 - 5496151, 5471939 - 5513264
    col_ex = load_exons(pd / "loci/col0_fdm1.gff3")
    alt_ex = [p for s, e in col_ex for p in (((s, 5471939), (5472167, e)) if s < 5471939 < 5472166 < e else ((s, e),))]
    lo, hi = min(s for s, _ in col_ex) - 200, max(e for _, e in col_ex) + 200
    inner = gs[1:3, 1:3].subgridspec(7, 1, height_ratios=[0.68, 0.56, 0.56, 0.56, 0.68, 0.68, 0.68], hspace=0.14)
    axes = [fig.add_subplot(inner[0, 0])] + [None] * 6
    for i in range(1, 7): axes[i] = fig.add_subplot(inner[i, 0], sharex=axes[0])
    for a in axes[:-1]: plt.setp(a.get_xticklabels(), visible=False)
    for gpos in (5471939, 5472164):
        for a in axes: a.axvline(gpos / 1000.0, color="#b8b8b8", ls=":", lw=0.75, zorder=0)

    ax_g = axes[0]
    for yi, (exs, col) in enumerate(((col_ex, NAVY), (alt_ex, SLATE))):
        ax_g.plot([exs[0][0] / 1000.0, exs[-1][1] / 1000.0], [yi, yi], color="#777777", lw=0.8, zorder=1)
        for s, e in exs:
            ax_g.add_patch(Rectangle((s / 1000.0, yi - 0.28), (e - s) / 1000.0, 0.56, facecolor=col, edgecolor=EDGE, lw=0.55, zorder=2))
    ax_g.set_yticks([0, 1], ["Col-0", "Ler/Cvi-0"], fontsize=7.0); ax_g.set_ylim(-0.55, 1.55); ax_g.invert_yaxis()
    ax_g.tick_params(axis="y", length=0, pad=4); ax_g.tick_params(axis="x", length=0)
    for sp in ("top", "right", "left"): ax_g.spines[sp].set_visible(False)
    ax_g.spines["bottom"].set(color=EDGE, linewidth=0.75)
    ax_g.legend(handles=[
        Line2D([0], [0], marker="o", color="none", mfc=ORANGE, mec=EDGE, mew=0.6, ms=5.5, label="5'SS"),
        Line2D([0], [0], marker="o", color="none", mfc=GREEN, mec=EDGE, mew=0.6, ms=5.5, label="3'SS"),
    ], loc="upper center", bbox_to_anchor=(0.5, 1.42), ncol=2, **LEG)

    rnas = [
        ("Col-0", load_juncs(pd / "loci/col0_fdm1.lc2.tsv", 5468000, 5473000)),
        ("Ler", load_juncs(pd / "loci/ler_fdm1.lc2.tsv", 5468000, 5473000, s_ler)),
        ("Cvi-0", load_juncs(pd / "loci/cvi0_fdm1.lc2.tsv", 5468000, 5473000, s_cvi)),
    ]
    for ax_r, (lbl, juncs) in zip(axes[1:4], rnas):
        mr = max((r for _, _, r in juncs), default=1)
        for s, e, r in juncs:
            mid, sp = (s + e) / 2000.0, (e - s) / 1000.0
            h = 0.28 + 0.62 * (np.log10(r + 1) / np.log10(mr + 1))
            ax_r.add_patch(Arc((mid, 0), sp, 2 * h, theta1=0, theta2=180, color="#111111", lw=1.0, zorder=2))
            ax_r.text(mid, h + 0.06, str(r), ha="center", va="bottom", fontsize=6.0, color="#111111")
        ax_r.set(ylim=(0, 1.32), yticks=[]); ax_r.set_ylabel(lbl, fontsize=7.0); ax_r.tick_params(axis="x", length=0)
        for sp in ("top", "right", "left"): ax_r.spines[sp].set_visible(False)
        ax_r.spines["bottom"].set(color=EDGE, linewidth=0.75)

    surfs = [
        ("Col-0", load_surf(pd / "loci/col0_fdm1.t01.bed")),
        ("Ler", load_surf(pd / "loci/ler_fdm1.t01.bed", s_ler)),
        ("Cvi-0", load_surf(pd / "loci/cvi0_fdm1.t01.bed", s_cvi)),
    ]
    for idx, (ax_s, (lbl, preds)) in enumerate(zip(axes[4:7], surfs)):
        for kd, pos, sc in preds:
            if lo <= pos <= hi:
                ax_s.vlines(pos / 1000.0, 0, sc, color="#333333", lw=0.75, zorder=2)
                ax_s.scatter(pos / 1000.0, sc, s=17, color=ORANGE if kd == "donor" else GREEN, edgecolors=EDGE, lw=0.5, zorder=3)
        ax_s.set(ylim=(0, 1.08), yticks=[0.0, 0.5, 1.0]); ax_s.set_ylabel(lbl, fontsize=7.0); style(ax_s, 7.0)
        if idx < 2: ax_s.tick_params(axis="x", length=0)

    axes[-1].set_xlim(lo / 1000.0, hi / 1000.0)
    axes[-1].set_xlabel("Chr1 (+, kb)", fontsize=8.0)
    axes[-1].ticklabel_format(axis="x", useOffset=False, style="plain")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gtf": cmd_gtf(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "pg_variants": cmd_pg_variants(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]))
    elif cmd == "pr": cmd_pr(Path(sys.argv[2]))
    elif cmd == "ids": cmd_overlap(Path(sys.argv[2]), Path(sys.argv[3]), True)
    elif cmd == "overlap": cmd_overlap(Path(sys.argv[2]), Path(sys.argv[3]), False)
    elif cmd == "natvar": cmd_natvar(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "plot": cmd_plot(Path(sys.argv[2]), Path(sys.argv[3]))
PYEOF
chmod +x "$ROOT/scripts/fig4.py"

# ---------------------------------------------------------------------------
# 2. PBS helper
# ---------------------------------------------------------------------------
write_pbs() {
  local fname="$1" jname="$2" cpus="$3" mem="$4" wall="$5"
  {
    cat <<HDR
#!/usr/bin/env bash
#PBS -N ${jname}
#PBS -q workq
#PBS -l select=1:ncpus=${cpus}:mem=${mem}
#PBS -l walltime=${wall}
#PBS -j oe
#PBS -o ${ROOT}/logs/${jname}.log
set -euo pipefail
ROOT="${ROOT}"
PG_FA_DIR="${PG_FA_DIR}"
PG_GFF_DIR="${PG_GFF_DIR}"
LOCAL_1001G_VCF="${LOCAL_1001G_VCF}"
BENCH_DIR="${BENCH_DIR}"
cd "\$ROOT"
export TMPDIR="\$ROOT/.tmp" UV_CACHE_DIR="\$ROOT/.tmp/uv_cache" RAYON_NUM_THREADS=${cpus} JAVA_HOME="\$ROOT/envs/dl"
export PATH="\$ROOT/envs/dl/bin:\$ROOT/envs/fig4/bin:/home/hyunsu.lim/.local/bin:/opt/bioapps/bin:\$PATH"
SURF="\$ROOT/surf/target/release/surf" MODEL="\$ROOT/models/surf_all.model" PY="\$ROOT/envs/fig4/bin/python"
HDR
    cat
  } > "$ROOT/pbs/$fname"
  chmod +x "$ROOT/pbs/$fname"
}

# ---------------------------------------------------------------------------
# Stage 1: Prep genomes, Liftoff GFF3/GTF, SURF model, 1001G CSV, and RNA-seq
# ---------------------------------------------------------------------------
write_pbs f4_01_prep.pbs f4_01_prep 32 48gb 12:00:00 <<'EOF'
# Link Col-0 & Cvi-0 genomes/GFF3s
[ -e "$ROOT/data/ref/Col-0.fasta" ] || ln -s "$PG_FA_DIR/Col-0.fasta" "$ROOT/data/ref/Col-0.fasta"
[ -e "$ROOT/data/ref/Col-0.liftoff.gff3" ] || ln -s "$PG_GFF_DIR/Col-0.corr.Athaliana_447_Araport11.liftoff.gff3_polished" "$ROOT/data/ref/Col-0.liftoff.gff3"
[ -e "$ROOT/data/cvi/Cvi-0.fasta" ] || ln -s "$PG_FA_DIR/Cvi-0.fasta" "$ROOT/data/cvi/Cvi-0.fasta"
[ -e "$ROOT/data/cvi/Cvi-0.liftoff.gff3" ] || ln -s "$PG_GFF_DIR/Cvi-0.corr.Athaliana_447_Araport11.liftoff.gff3_polished" "$ROOT/data/cvi/Cvi-0.liftoff.gff3"

# Download Ler-0 reference assembly (GCA_900660825.1) & run Liftoff if missing
if [ ! -s "$ROOT/data/ler/Ler.fasta" ]; then
  curl -fL --retry 5 "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/900/660/825/GCA_900660825.1_Ler_0_v1/GCA_900660825.1_Ler_0_v1_genomic.fna.gz" \
    | gunzip -c > "$ROOT/data/ler/Ler.fasta"
fi
if [ ! -s "$ROOT/data/ler/Ler.liftoff.gff3_polished" ]; then
  liftoff -p 32 -copies -sc 0.90 -polish -g "$ROOT/data/ref/Col-0.liftoff.gff3" \
    -o "$ROOT/data/ler/Ler.liftoff.gff3" "$ROOT/data/ler/Ler.fasta" "$ROOT/data/ref/Col-0.fasta"
fi

# Train SURF model (or reuse trained Arabidopsis model from Figure 3 benchmark)
if [ ! -s "$MODEL" ]; then
  if [ -s "$BENCH_DIR/results/arabidopsis/surf_all.model" ]; then
    cp -f "$BENCH_DIR/results/arabidopsis/surf_all.model" "$MODEL"
  else
    "$SURF" --train "$ROOT/data/ref/Col-0.fasta" -g "$ROOT/data/ref/Col-0.liftoff.gff3" -o "$MODEL"
  fi
fi

# Official 1001G 1,135 accessions metadata CSV (download & normalize Title Case groups if missing)
if [ ! -s "$ROOT/data/1001g/1001G_1135_Accessions_1135.csv" ]; then
  curl -fL --retry 5 -o "$TMPDIR/1135.json" "https://1001genomes.org/json/1135_accessions_table.json"
  "$PY" -c 'import csv,json,sys
m={"asia":"Asia","relict":"Relict","south_sweden":"South Sweden","central_europe":"Central Europe","north_sweden":"North Sweden",
   "admixed":"Admixed","spain":"Spain","western_europe":"Western Europe","italy_balkan_caucasus":"Italy Balkan Caucasus","germany":"Germany"}
with open(sys.argv[2],"wt",encoding="utf-8",newline="\n") as f:
  w=csv.writer(f); w.writerow(["ID","Name","Admixture_Group"])
  for r in json.loads(open(sys.argv[1]).read()):
    w.writerow([r["Accession_ID"],r["Accession_Name"],m.get(r["Admixture_Group"],r["Admixture_Group"])])' \
    "$TMPDIR/1135.json" "$ROOT/data/1001g/1001G_1135_Accessions_1135.csv"
  rm -f "$TMPDIR/1135.json"
fi

# LeafCutter2 GTFs & RNA-seq FASTQs (skipped if LeafCutter2 outputs already exist)
dl_srr() {
  local run="$1" outdir="$2"
  [ -s "$outdir/${run}_1.fastq.gz" ] && [ -s "$outdir/${run}_2.fastq.gz" ] && return 0
  prefetch --max-size 20G -O "$TMPDIR" "$run" >/dev/null
  local sra; sra=$(find "$TMPDIR/$run" -maxdepth 1 -name "${run}*.sra*" | head -n 1)
  fasterq-dump "$sra" --split-files -e 16 -t "$TMPDIR" -O "$TMPDIR" -f >/dev/null
  pigz -p 16 -c "$TMPDIR/${run}_1.fastq" > "$outdir/${run}_1.fastq.gz"
  pigz -p 16 -c "$TMPDIR/${run}_2.fastq" > "$outdir/${run}_2.fastq.gz"
  rm -rf "$TMPDIR/$run" "$TMPDIR/${run}_"*.fastq
}
if [ ! -s "$ROOT/leafcutter2/ler_const/ler_const.junction_counts.const.gz" ]; then
  [ -s "$ROOT/data/ler/Ler.lc2.gtf" ] || "$PY" "$ROOT/scripts/fig4.py" gtf "$ROOT/data/ler/Ler.liftoff.gff3_polished" "$ROOT/data/ler/Ler.lc2.gtf"
  for r in SRR9113091 SRR9113092 SRR9113093; do dl_srr "$r" "$ROOT/data/rnaseq/ler"; done
fi
if [ ! -s "$ROOT/leafcutter2/cvi_const/cvi_const.junction_counts.const.gz" ]; then
  [ -s "$ROOT/data/cvi/Cvi-0.lc2.gtf" ] || "$PY" "$ROOT/scripts/fig4.py" gtf "$ROOT/data/cvi/Cvi-0.liftoff.gff3" "$ROOT/data/cvi/Cvi-0.lc2.gtf"
  for r in ERR754055 ERR754056 ERR754070 ERR754076; do dl_srr "$r" "$ROOT/data/rnaseq/cvi"; done
fi
echo "DONE f4_01_prep"
EOF

# ---------------------------------------------------------------------------
# Stage 2a & 2b: Ler & Cvi-0 HISAT2 alignment + LeafCutter2 junction clustering
# ---------------------------------------------------------------------------
for pair in "ler:Ler:$ROOT/data/ler/Ler.fasta:$ROOT/data/ler/Ler.lc2.gtf:SRR9113091 SRR9113092 SRR9113093" \
            "cvi:Cvi-0:$ROOT/data/cvi/Cvi-0.fasta:$ROOT/data/cvi/Cvi-0.lc2.gtf:ERR754055 ERR754056 ERR754070 ERR754076"; do
  IFS=: read -r tag name fa gtf runs <<< "$pair"
  write_pbs "f4_02_${tag}.pbs" "f4_02_${tag}" 32 48gb 12:00:00 <<EOF
[ -s "\$ROOT/leafcutter2/${tag}_const/${tag}_const.junction_counts.const.gz" ] && exit 0
IDX="\$ROOT/align/${tag}/${tag}_idx"
[ -f "\${IDX}.1.ht2" ] || hisat2-build -p 32 "${fa}" "\$IDX"
: > "\$ROOT/align/${tag}/juncfiles.txt"
for run in ${runs}; do
  BAM="\$ROOT/align/${tag}/\${run}.sorted.bam" JUNC="\$ROOT/align/${tag}/\${run}.junc"
  if [ ! -s "\$BAM" ]; then
    hisat2 -p 32 --dta --max-intronlen 20000 -x "\$IDX" -1 "\$ROOT/data/rnaseq/${tag}/\${run}_1.fastq.gz" -2 "\$ROOT/data/rnaseq/${tag}/\${run}_2.fastq.gz" \
      | samtools view -@ 8 -b -F 4 -q 10 - | samtools sort -@ 16 -m 2G -o "\$BAM" -
    samtools index -@ 8 "\$BAM"
  fi
  regtools junctions extract -a 8 -m 20 -M 20000 -s XS "\$BAM" -o "\$JUNC"
  printf "%s\t%s\n" "\$JUNC" "\$run" >> "\$ROOT/align/${tag}/juncfiles.txt"
done
leafcutter2 -j "\$ROOT/align/${tag}/juncfiles.txt" -r "\$ROOT/leafcutter2/${tag}_const" -o "${tag}_const" \
  -G "${fa}" -A "${gtf}" -l 20000 -C -gn gene_name -tn transcript_name -t transcript_type
echo "DONE f4_02_${tag}"
EOF
done

# ---------------------------------------------------------------------------
# Stage 3: 69-pangenome SURF predictions & per-ecotype Gain/Loss calling
# ---------------------------------------------------------------------------
write_pbs f4_03_pangenome.pbs f4_03_pangenome 64 64gb 12:00:00 <<'EOF'
[ -s "$ROOT/surf_pred/pangenome/Col-0.surf.bed" ] || "$SURF" "$ROOT/data/ref/Col-0.fasta" --model "$MODEL" --threshold 0.5 -o "$ROOT/surf_pred/pangenome/Col-0.surf.bed"
for fa in "$PG_FA_DIR"/*.fasta; do
  [[ "$fa" == *.fasta.1.fasta ]] && continue
  acc=$(basename "$fa" .fasta)
  [ "$acc" = "Col-0" ] && continue
  [ -s "$ROOT/pangenome_profile/per_acc/${acc}.variants.tsv" ] && continue
  bed="$ROOT/surf_pred/pangenome/${acc}.surf.bed"
  gff="$PG_GFF_DIR/${acc}.corr.Athaliana_447_Araport11.liftoff.gff3_polished"
  [ -s "$bed" ] || "$SURF" "$fa" --model "$MODEL" --threshold 0.5 -o "$bed"
  [ -s "$gff" ] && "$PY" "$ROOT/scripts/fig4.py" pg_variants "$ROOT" "$acc" "$fa" "$gff" "$bed"
done
echo "DONE f4_03_pangenome"
EOF

# ---------------------------------------------------------------------------
# Stage 4: PR curves, 1001G SnpEff overlap, FDM1 tracks & natural variation, plot
# ---------------------------------------------------------------------------
write_pbs f4_04_figure4.pbs f4_04_figure4 64 64gb 06:00:00 <<'EOF'
# 1. Ler & Cvi-0 PR curves
for eco in Ler Cvi-0; do
  fa=$([ "$eco" = Ler ] && echo "$ROOT/data/ler/Ler.fasta" || echo "$ROOT/data/cvi/Cvi-0.fasta")
  [ -s "$ROOT/surf_pred/ecotypes/${eco}.t001.surf.bed" ] || "$SURF" "$fa" --model "$MODEL" --threshold 0.01 -o "$ROOT/surf_pred/ecotypes/${eco}.t001.surf.bed"
done
[ -s "$ROOT/plots_data/pr_curves.json" ] || "$PY" "$ROOT/scripts/fig4.py" pr "$ROOT"

# 2. 1001G SnpEff overlap & pangenome Gain/Loss table
"$PY" "$ROOT/scripts/fig4.py" ids "$ROOT" "$PG_FA_DIR"
if [ ! -s "$ROOT/data/1001g/1001g_splice_snpeff.vcf" ]; then
  mkdir -p "$ROOT/data/1001g/snpeff_data"
  bcftools view --threads 16 -S "$ROOT/data/1001g/matched_1001g_ids.txt" --force-samples -c 1 -G -O v "$LOCAL_1001G_VCF" \
    | snpEff -Xmx16g -dataDir "$ROOT/data/1001g/snpeff_data" -noStats -no-downstream -no-upstream -no-intergenic Arabidopsis_thaliana \
    | grep -E '^#CHROM|splice_(donor|acceptor|region)_variant' > "$ROOT/data/1001g/1001g_splice_snpeff.vcf"
fi
"$PY" "$ROOT/scripts/fig4.py" overlap "$ROOT" "$PG_FA_DIR"

# 3. FDM1 (AT1G15910) Col-0, Ler, Cvi-0 SURF + RNA-seq tracks & 1001G natural variation
extract_locus() {
  local gid="$1" fa="$2" gff="$3" out_gff="$4" out_bed="$5"
  grep "$gid" "$gff" > "$out_gff"
  read -r ch gs ge st <<< "$(awk -F"\t" '$3=="gene"{print $1, $4, $5, $7; exit}' "$out_gff")"
  local s=$((gs > 50000 ? gs - 50000 : 1)) e=$((ge + 50000))
  samtools faidx "$fa" "${ch}:${s}-${e}" | sed "1s/.*/>${ch}/" > "$TMPDIR/l.fa"
  "$SURF" "$TMPDIR/l.fa" --model "$MODEL" --threshold 0.1 -o "$TMPDIR/l.bed"
  awk -v off="$((s - 1))" -v st="$st" -v lo="$((gs - 500))" -v hi="$((ge + 500))" \
    'BEGIN{OFS="\t"} $6==st {p=$2+off; if(p>=lo && p<=hi){$2=p; $3=$3+off; print}}' "$TMPDIR/l.bed" > "$out_bed"
  rm -f "$TMPDIR/l.fa" "$TMPDIR/l.bed"
}
extract_locus AT1G15910 "$ROOT/data/ref/Col-0.fasta" "$ROOT/data/ref/Col-0.liftoff.gff3" "$ROOT/plots_data/loci/col0_fdm1.gff3" "$ROOT/plots_data/loci/col0_fdm1.t01.bed"
extract_locus AT1G15910 "$ROOT/data/ler/Ler.fasta" "$ROOT/data/ler/Ler.liftoff.gff3_polished" "$ROOT/plots_data/loci/ler_fdm1.gff3" "$ROOT/plots_data/loci/ler_fdm1.t01.bed"
extract_locus AT1G15910 "$ROOT/data/cvi/Cvi-0.fasta" "$ROOT/data/cvi/Cvi-0.liftoff.gff3" "$ROOT/plots_data/loci/cvi0_fdm1.gff3" "$ROOT/plots_data/loci/cvi0_fdm1.t01.bed"

zcat "$ROOT/leafcutter2/ler_const/ler_const.junction_counts.const.gz" | awk 'NR==1{print;next}{split($1,a,":");if(a[1]=="Chr1"&&a[2]+0>=5492000&&a[3]+0<=5497000)print}' > "$ROOT/plots_data/loci/ler_fdm1.lc2.tsv"
zcat "$ROOT/leafcutter2/cvi_const/cvi_const.junction_counts.const.gz" | awk 'NR==1{print;next}{split($1,a,":");if(a[1]=="Chr1"&&a[2]+0>=5509000&&a[3]+0<=5514000)print}' > "$ROOT/plots_data/loci/cvi0_fdm1.lc2.tsv"

if [ ! -s "$ROOT/plots_data/loci/col0_fdm1.lc2.tsv" ]; then
  W="$TMPDIR/col0_fdm1_rna"; mkdir -p "$W"
  samtools faidx "$ROOT/data/ref/Col-0.fasta" Chr1:5466500-5474500 | sed '1s/.*/>Chr1/' > "$W/f.fa"
  hisat2-build -p 16 "$W/f.fa" "$W/idx" >/dev/null 2>&1
  prefetch --max-size 20G -O "$W" SRR9113088 >/dev/null 2>&1
  fasterq-dump "$(find "$W/SRR9113088" -maxdepth 1 -name 'SRR9113088*.sra*' | head -n1)" --split-files -e 16 -t "$W" -O "$W" -f >/dev/null 2>&1
  hisat2 -p 32 --dta --no-unal -x "$W/idx" -1 "$W/SRR9113088_1.fastq" -2 "$W/SRR9113088_2.fastq" 2>/dev/null | samtools sort -@ 8 -o "$W/c.bam" -
  samtools index "$W/c.bam"
  "$PY" -c 'import sys,pysam;from collections import Counter;c=Counter()
for r in pysam.AlignmentFile(sys.argv[1],"rb").fetch():
  p=r.reference_start
  for op,ln in (r.cigartuples or []):
    if op==3: c[(p+5466499,p+ln+5466499)]+=1; p+=ln
    elif op in (0,2,7,8): p+=ln
open(sys.argv[2],"w").write("chrom SRR9113088\n"+"".join(f"Chr1:{s}:{e}:clu_col_+:PR {n}\n" for (s,e),n in sorted(c.items())))' "$W/c.bam" "$ROOT/plots_data/loci/col0_fdm1.lc2.tsv"
  rm -rf "$W"
fi

bcftools view "$LOCAL_1001G_VCF" 1:5468951-5468951 > "$TMPDIR/fdm1.vcf"
"$PY" "$ROOT/scripts/fig4.py" natvar "$ROOT" "$TMPDIR/fdm1.vcf"
rm -f "$TMPDIR/fdm1.vcf"

# 4. Render Figure 4
uv run --with matplotlib --with numpy python3 "$ROOT/scripts/fig4.py" plot "$ROOT" "$ROOT/plots_data/figure4.svg"
echo "DONE f4_04_figure4"
EOF

# ---------------------------------------------------------------------------
# 3. Submit PBS DAG: 01_prep -> (02_ler, 02_cvi, 03_pangenome) -> 04_figure4
# ---------------------------------------------------------------------------
j1=$(qsub "$ROOT/pbs/f4_01_prep.pbs")
j2a=$(qsub -W "depend=afterok:${j1}" "$ROOT/pbs/f4_02_ler.pbs")
j2b=$(qsub -W "depend=afterok:${j1}" "$ROOT/pbs/f4_02_cvi.pbs")
j3=$(qsub -W "depend=afterok:${j1}" "$ROOT/pbs/f4_03_pangenome.pbs")
j4=$(qsub -W "depend=afterok:${j2a}:${j2b}:${j3}" "$ROOT/pbs/f4_04_figure4.pbs")
echo "Submitted Figure 4 end-to-end DAG: prep=$j1 ler=$j2a cvi=$j2b pg=$j3 fig4=$j4"
