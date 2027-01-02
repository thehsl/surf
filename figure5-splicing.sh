#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/data1/HS/261230-figure5-splicing}"
PG_FA_DIR="${PG_FA_DIR:-/data2/250325-atog-pangenome/At-pangenome/fasta}"
PG_GFF_DIR="${PG_GFF_DIR:-/data1/250303-arabidopsis-pangenome/upload_gene_gff}"
BENCH_DIR="${BENCH_DIR:-/data1/HS/261227-surf-figure3-bench}"

cd "$ROOT"
mkdir -p "$ROOT"/{data/{ref,ler,cvi,rnaseq/{col0,ler,cvi}},envs,logs,pbs,scripts,models,surf_pred/{pangenome,ecotypes},align/{col0,ler,cvi},leafcutter2/{col0_const,ler_const,cvi_const},pangenome_profile/per_acc,plots_data/loci,.tmp}
export PATH="/home/hyunsu.lim/.cargo/bin:/home/hyunsu.lim/.local/bin:/opt/bioapps/bin:$PATH"

[ -x "$ROOT/surf/target/release/surf" ] || cargo build --release --manifest-path "$ROOT/surf/Cargo.toml"

ENV_DIR="$ROOT/envs/fig4"
if [ ! -x "$ENV_DIR/bin/leafcutter2" ] || [ ! -x "$ENV_DIR/bin/regtools" ] || [ ! -x "$ENV_DIR/bin/liftoff" ]; then
  micromamba create -y -p "$ENV_DIR" -c conda-forge -c bioconda \
    python=3.11 regtools liftoff minimap2 samtools bedtools gffread hisat2 \
    pysam numpy scipy biopython pip git
  "$ENV_DIR/bin/pip" install --no-cache-dir "setuptools<81" "git+https://github.com/leafcutter2/leafcutter2.git"
fi

DL_DIR="$ROOT/envs/dl"
if [ ! -x "$DL_DIR/bin/pigz" ] || [ ! -x "$DL_DIR/bin/prefetch" ]; then
  micromamba create -y -p "$DL_DIR" -c conda-forge -c bioconda pigz sra-tools
fi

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
CHROMS = {"Chr1", "Chr2", "Chr3", "Chr4", "Chr5", "OZ408683.1", "OZ408684.1", "OZ408685.1", "OZ408686.1", "OZ408687.1"}
OZ_TO_CHR = {"OZ408683.1": "Chr1", "OZ408684.1": "Chr2", "OZ408685.1": "Chr3", "OZ408686.1": "Chr4", "OZ408687.1": "Chr5"}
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
                tid = clean_id(a.get("standard_name") or a.get("ID", ""))
                gid = clean_id(a.get("locus_tag") or a.get("Parent", "").split(",")[0] or tid)
                tx_gene[a.get("ID", "")] = (gid, tid)
                attr = f'gene_id "{gid}"; gene_name "{gid}"; transcript_id "{tid}"; transcript_name "{tid}"; transcript_type "protein_coding";'
                fout.write("\t".join([c[0], "Liftoff", "transcript", c[3], c[4], ".", c[6], ".", attr]) + "\n")
            elif ft in ("exon", "CDS"):
                for p in a.get("Parent", "").split(","):
                    p = p.strip()
                    if p not in tx_gene: continue
                    gid, tid = tx_gene[p]
                    attr = f'gene_id "{gid}"; gene_name "{gid}"; transcript_id "{tid}"; transcript_name "{tid}"; transcript_type "protein_coding";'
                    fout.write("\t".join([c[0], "Liftoff", ft, c[3], c[4], ".", c[6], c[7], attr]) + "\n")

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
            gid = clean_id(a.get("locus_tag") or a.get("Name") or a.get("ID", ""))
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

HALO = 340

def _dinuc(fa: dict[str, str], ch: str, pos: int, st: str) -> str:
    if pos < 0 or ch not in fa or pos + 2 > len(fa[ch]): return "--"
    d = fa[ch][pos:pos + 2]
    return d.translate(RC)[::-1] if st == "-" else d

def cmd_pg_variants(root: Path, acc: str, acc_fa: Path, acc_gff: Path, acc_bed: Path) -> None:
    out_tsv = root / f"pangenome_profile/per_acc/{acc}.variants.tsv"
    if out_tsv.exists() and out_tsv.stat().st_size > 0: return
    col_fa, acc_seq = load_fa(root / "data/ref/Col-CC.fasta"), load_fa(acc_fa)
    col_genes, acc_genes = _load_genes(root / "data/ref/Col-CC.gff3"), _load_genes(acc_gff)
    col_bed, a_bed = _load_bed_by_chrom(root / "surf_pred/pangenome/Col-CC.surf.bed"), _load_bed_by_chrom(acc_bed)
    rows = []
    for gid in sorted(set(col_genes) & set(acc_genes)):
        cc, cs, ce, cst = col_genes[gid]
        ac, as_, ae, ast = acc_genes[gid]
        if cst != ast: continue
        roff, qoff = max(0, cs - HALO - 1), max(0, as_ - HALO - 1)
        rseq, qseq = col_fa[cc][roff:ce + HALO], acc_seq[ac][qoff:ae + HALO]
        if len(rseq) > 60000 or len(qseq) > 60000: continue
        r2q, q2r = _align_map(rseq, qseq)
        if not r2q: continue
        for kd in ("donor", "acceptor"):
            csites, asites = _query_bed(col_bed, cc, cst, kd, cs, ce), _query_bed(a_bed, ac, ast, kd, as_, ae)
            for ap, asc in asites.items():
                if asc < 0.5: continue
                rp = q2r.get(ap - qoff)
                cp = (rp + roff) if rp is not None else -1
                csc = csites.get(cp, 0.0) if cp >= 0 else 0.0
                if csc < 0.1:
                    ad, cd = _dinuc(acc_seq, ac, ap, ast), _dinuc(col_fa, cc, cp, cst)
                    mc = "indel" if cp < 0 else ("sub" if ad != cd else "cis")
                    rows.append((acc, gid, "gain", kd, ac, ap, ast, f"{asc:.6f}", cc, cp, cst, f"{csc:.6f}", ad, cd, mc))
            for cp, csc in csites.items():
                if csc < 0.5: continue
                qp = r2q.get(cp - roff)
                ap = (qp + qoff) if qp is not None else -1
                asc = asites.get(ap, 0.0) if ap >= 0 else 0.0
                if asc < 0.1:
                    ad, cd = _dinuc(acc_seq, ac, ap, ast), _dinuc(col_fa, cc, cp, cst)
                    mc = "indel" if ap < 0 else ("sub" if ad != cd else "cis")
                    rows.append((acc, gid, "loss", kd, ac, ap, ast, f"{asc:.6f}", cc, cp, cst, f"{csc:.6f}", ad, cd, mc))
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_tsv, "wt", encoding="utf-8", newline="\n") as fh:
        fh.write("accession\tgene_id\tevent\tkind\tacc_chrom\tacc_pos\tacc_strand\tacc_score\tcol_chrom\tcol_pos\tcol_strand\tcol_score\tacc_dinuc\tcol_dinuc\tmechanism\n")
        for r in rows: fh.write("\t".join(map(str, r)) + "\n")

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
                gid = clean_id(next((x[10:] for x in c[8].split(";") if x.startswith("locus_tag=")),
                               next((x[5:] for x in c[8].split(";") if x.startswith("Name=")),
                               next((x[3:].split(".")[0] for x in c[8].split(";") if x.startswith("ID=")), ""))))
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
        "Col-0": eval_eco(root / "surf_pred/ecotypes/Col-CC.t001.surf.bed", root / "data/ref/Col-CC.gff3",
                          root / "leafcutter2/col0_const/clustering/col0_const_junction_classifications.txt",
                          root / "leafcutter2/col0_const/col0_const.junction_counts.const.gz"),
        "Ler": eval_eco(root / "surf_pred/ecotypes/Ler.t001.surf.bed", root / "data/ler/Ler.liftoff.gff3_polished",
                        root / "leafcutter2/ler_const/clustering/ler_const_junction_classifications.txt",
                        root / "leafcutter2/ler_const/ler_const.junction_counts.const.gz"),
        "Cvi-0": eval_eco(root / "surf_pred/ecotypes/Cvi-0.t001.surf.bed", root / "data/cvi/Cvi-0.liftoff.gff3",
                          root / "leafcutter2/cvi_const/clustering/cvi_const_junction_classifications.txt",
                          root / "leafcutter2/cvi_const/cvi_const.junction_counts.const.gz"),
    }
    (root / "plots_data/pr_curves.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

def cmd_pg_stats(root: Path) -> None:
    rows, mech = [], defaultdict(Counter)
    site_accs: dict[tuple, set[str]] = defaultdict(set)
    for vf in sorted((root / "pangenome_profile/per_acc").glob("*.variants.tsv")):
        acc = vf.name.replace(".variants.tsv", "")
        if acc == "Col-0": continue
        dg = ag = dl = al = 0
        with open(vf, "rt", encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                gid = r["gene_id"].strip()
                if not AT_RE.fullmatch(gid): continue
                ev, kd, ap, cp = r["event"], r["kind"], int(r["acc_pos"]), int(r["col_pos"])
                if ev == "gain" and kd == "donor": dg += 1
                elif ev == "gain" and kd == "acceptor": ag += 1
                elif ev == "loss" and kd == "donor": dl += 1
                elif ev == "loss" and kd == "acceptor": al += 1
                ad, cd = r.get("acc_dinuc", "--"), r.get("col_dinuc", "--")
                mc = "indel" if (cp < 0 or ap < 0) else ("sub" if ad != cd else "cis")
                mech[ev][mc] += 1
                if cp >= 0: site_accs[(ev, gid, kd, cp)].add(acc)
        rows.append((acc, dg, ag, dl, al, dg + ag + dl + al))

    pd = root / "plots_data"
    pd.mkdir(parents=True, exist_ok=True)
    with open(pd / "pangenome_ecotype_gain_loss.tsv", "wt", encoding="utf-8", newline="\n") as fh:
        fh.write("accession\td_gain\ta_gain\td_loss\ta_loss\ttotal\n")
        for acc, dg, ag, dl, al, t in sorted(rows, key=lambda x: -x[5]):
            fh.write(f"{acc}\t{dg}\t{ag}\t{dl}\t{al}\t{t}\n")

    with open(pd / "pangenome_mechanisms.tsv", "wt", encoding="utf-8", newline="\n") as fh:
        fh.write("event\tsub\tindel\tcis\n")
        for ev in ("gain", "loss"):
            c = mech[ev]
            fh.write(f"{ev}\t{c['sub']}\t{c['indel']}\t{c['cis']}\n")

    sfs = defaultdict(Counter)
    for (ev, _, _, _), accs in site_accs.items():
        sfs[ev][len(accs)] += 1
    with open(pd / "pangenome_sfs.tsv", "wt", encoding="utf-8", newline="\n") as fh:
        fh.write("k\tgain\tloss\ttotal\n")
        for k in range(1, 70):
            g, l = sfs["gain"][k], sfs["loss"][k]
            fh.write(f"{k}\t{g}\t{l}\t{g + l}\n")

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
        return sorted({(int(c[3]), int(c[4])) for ln in open(p) if ln[0] != "#"
                       for c in [ln.rstrip().split("\t")]
                       if len(c) == 9 and c[2] == "exon" and ("Parent=rna-" in c[8] or ".1." in c[8])})

    def load_juncs(p: Path, lo: int, hi: int, strand: str = "-", shift: int = 0):
        best = {}
        with open(p) as fh:
            fh.readline()
            for ln in fh:
                c = ln.split()
                if len(c) < 2: continue
                k = c[0].split(":")
                if len(k) < 4 or k[3].split("_")[-1] != strand: continue
                s, e, r = int(k[1]) + shift, int(k[2]) + shift, sum(int(x) for x in c[1:])
                key = e if strand == "-" else s
                if lo <= s and e <= hi and r >= 5 and (key not in best or r > best[key][2]):
                    best[key] = (s, e, r)
        return sorted(best.values())

    def load_surf(p: Path, shift: int = 0):
        return [(c[3], int(c[1]) + shift, float(c[4])) for ln in open(p) if ln[0] != "#"
                for c in [ln.rstrip().split("\t")] if len(c) >= 6]

    csv_in = root if root.is_file() else (root / "figure5-splicing_results.csv")
    if csv_in.exists() and not (pd / "pr_curves.json").exists():
        pr_curves_d: dict[str, dict] = {}
        rows = []
        mrows = {}
        sfs_rows = []
        col_ex = []
        rna_map: dict[str, list] = {"Col-0": [], "Ler": [], "Cvi-0": []}
        surf_map: dict[str, list] = {"Col-CC": [], "Ler": [], "Cvi-0": []}
        with open(csv_in, encoding="utf-8") as cf:
            for r in csv.DictReader(cf):
                pn, gp, it = r["panel"], r["group"], r["item"]
                if pn == "pr_op05":
                    pr_curves_d.setdefault(gp, {"recall": [], "precision": [], "op05": [float(r["v1"]), float(r["v2"])]})
                elif pn == "pr_curve":
                    d0 = pr_curves_d.setdefault(gp, {"recall": [], "precision": [], "op05": [0.0, 0.0]})
                    d0["recall"].append(float(r["v1"]))
                    d0["precision"].append(float(r["v2"]))
                elif pn == "ecotype_gain_loss":
                    rows.append({"accession": gp, "d_gain": r["v1"], "a_gain": r["v2"], "d_loss": r["v3"], "a_loss": r["v4"]})
                elif pn == "mechanism":
                    mrows[gp] = {"sub": r["v1"], "indel": r["v2"], "cis": r["v3"]}
                elif pn == "sfs":
                    sfs_rows.append({"k": r["item"], "gain": r["v1"], "loss": r["v2"]})
                elif pn == "fdm1_exon":
                    col_ex.append((int(r["v1"]), int(r["v2"])))
                elif pn == "fdm1_rnaseq":
                    rna_map[gp].append((int(r["v1"]), int(r["v2"]), int(r["v3"])))
                elif pn == "fdm1_surf":
                    surf_map[gp].append((it, int(r["v1"]), float(r["v2"])))
        pr = {k: {"expressed_gene": v} for k, v in pr_curves_d.items()}
        lo, hi = min(s for s, _ in col_ex) - 200, max(e for _, e in col_ex) + 200
        rnas = [("Col-0", rna_map["Col-0"]), ("Ler", rna_map["Ler"]), ("Cvi-0", rna_map["Cvi-0"])]
        surfs = [("Col-CC", surf_map["Col-CC"]), ("Ler", surf_map["Ler"]), ("Cvi-0", surf_map["Cvi-0"])]
    else:
        pr = json.loads((pd / "pr_curves.json").read_text())
        rows = list(csv.DictReader(open(pd / "pangenome_ecotype_gain_loss.tsv"), delimiter="\t"))
        mrows = {r["event"]: r for r in csv.DictReader(open(pd / "pangenome_mechanisms.tsv"), delimiter="\t")}
        sfs_rows = list(csv.DictReader(open(pd / "pangenome_sfs.tsv"), delimiter="\t"))
        s_ler, s_cvi = 5472921 - 5496151, 5472921 - 5513264
        col_ex = load_exons(pd / "loci/colcc_fdm1.gff3")
        lo, hi = min(s for s, _ in col_ex) - 200, max(e for _, e in col_ex) + 200
        rnas = [
            ("Col-0", load_juncs(pd / "loci/colcc_fdm1.lc2.tsv", 5469000, 5474000, "+")),
            ("Ler", load_juncs(pd / "loci/ler_fdm1.lc2.tsv", 5469000, 5474000, "+", s_ler)),
            ("Cvi-0", load_juncs(pd / "loci/cvi0_fdm1.lc2.tsv", 5469000, 5474000, "+", s_cvi)),
        ]
        surfs = [
            ("Col-CC", load_surf(pd / "loci/colcc_fdm1.t01.bed")),
            ("Ler", load_surf(pd / "loci/ler_fdm1.t01.bed", s_ler)),
            ("Cvi-0", load_surf(pd / "loci/cvi0_fdm1.t01.bed", s_cvi)),
        ]
        out_csv5 = pd / "figure5-splicing_results.csv"
        with open(out_csv5, "wt", encoding="utf-8", newline="\n") as cf5:
            w5 = csv.writer(cf5)
            w5.writerow(["panel", "group", "item", "v1", "v2", "v3", "v4"])
            for eco in ("Col-0", "Ler", "Cvi-0"):
                if eco not in pr: continue
                d = pr[eco]["expressed_gene"]
                w5.writerow(["pr_op05", eco, "0.5", d["op05"][0], d["op05"][1], "", ""])
            for idx_e, r in enumerate(rows, 1):
                w5.writerow(["ecotype_gain_loss", r["accession"], str(idx_e), r["d_gain"], r["a_gain"], r["d_loss"], r["a_loss"]])
            for ev in ("gain", "loss"):
                r = mrows[ev]
                w5.writerow(["mechanism", ev, "all", r["sub"], r["indel"], r["cis"], ""])
            for r in sfs_rows:
                w5.writerow(["sfs", "shared_ecotypes", r["k"], r["gain"], r["loss"], r.get("total", ""), ""])
            for idx_x, (s, e) in enumerate(col_ex, 1):
                w5.writerow(["fdm1_exon", "Col-CC", str(idx_x), s, e, "", ""])
            for lbl, juncs in rnas:
                for idx_j, (s, e, rd) in enumerate(juncs, 1):
                    w5.writerow(["fdm1_rnaseq", lbl, str(idx_j), s, e, rd, ""])
            for lbl, preds in surfs:
                for kd, pos, sc in preds:
                    if lo <= pos <= hi:
                        w5.writerow(["fdm1_surf", lbl, kd, pos, round(sc, 6), "", ""])

    fig = plt.figure(figsize=(11.8, 8.8))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.05, 0.95, 1.05], width_ratios=[1.05, 1.0, 1.0], wspace=0.34, hspace=0.76)

    ax = fig.add_subplot(gs[0, 0])
    rg = np.linspace(0.01, 1.0, 400)
    for f1 in (0.2, 0.4, 0.6, 0.8, 0.9):
        m = 2 * rg - f1 > 0
        p = (f1 * rg[m]) / (2 * rg[m] - f1)
        v = (p >= 0) & (p <= 1.02)
        ax.plot(rg[m][v], p[v], color="#dcdcdc", ls="--", lw=0.75, zorder=1)
    pr_styles = [("Col-0", GREEN, "^"), ("Ler", ORANGE, "D"), ("Cvi-0", SKY, "o")]
    pr_handles = []
    for eco, col, mk in pr_styles:
        if eco not in pr: continue
        d = pr[eco]["expressed_gene"]
        ax.plot(d["recall"], d["precision"], color=col, lw=1.6, zorder=3)
        ax.scatter([d["op05"][0]], [d["op05"][1]], s=30, marker=mk, color=col, edgecolors=EDGE, lw=0.7, zorder=4)
        pr_handles.append(Line2D([0], [0], color=col, lw=1.6, marker=mk, mfc=col, mec=EDGE, mew=0.7, ms=5.0, label=eco))
    ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xticks=[0, 0.2, 0.4, 0.6, 0.8, 0.8 + 0.2][:6], yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
           xlabel="Recall", ylabel="Precision", box_aspect=1.0)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.xaxis.label.set_size(8.2); ax.yaxis.label.set_size(8.2); style(ax)
    ax.legend(handles=pr_handles, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=len(pr_handles), **{**LEG, "columnspacing": 0.7})

    ax = fig.add_subplot(gs[0, 1:3])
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

    ax = fig.add_subplot(gs[1, 0])
    mkeys = [("sub", "Sub"), ("indel", "InDel"), ("cis", "cis")]
    mx = np.arange(len(mkeys))
    mg_pct, ml_pct = [], []
    for k, _ in mkeys:
        g, l = int(mrows["gain"][k]), int(mrows["loss"][k])
        t = max(1, g + l)
        mg_pct.append(100.0 * g / t); ml_pct.append(100.0 * l / t)
    ax.bar(mx, mg_pct, width=0.58, color=ORANGE, edgecolor=EDGE, lw=0.45, zorder=2)
    ax.bar(mx, ml_pct, width=0.58, bottom=mg_pct, color=NAVY, edgecolor=EDGE, lw=0.45, zorder=2)
    ax.set_xticks(mx, [lbl for _, lbl in mkeys], fontsize=7.6)
    ax.set_xlim(-0.55, len(mkeys) - 0.45)
    ax.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100], ylabel="Proportion (%)")
    ax.yaxis.label.set_size(8.0)
    ax.grid(axis="y", color="#e6e6e6", ls="--", lw=0.6, zorder=0); ax.set_axisbelow(True); style(ax, 7.3)
    ax.legend(handles=[
        Patch(facecolor=ORANGE, edgecolor=EDGE, lw=0.5, label="Gain"),
        Patch(facecolor=NAVY, edgecolor=EDGE, lw=0.5, label="Loss"),
    ], loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, **LEG)

    ax = fig.add_subplot(gs[2, 0])
    ks = np.array([int(r["k"]) for r in sfs_rows])
    sg = np.array([int(r["gain"]) for r in sfs_rows])
    sl = np.array([int(r["loss"]) for r in sfs_rows])
    ax.bar(ks, sg, width=0.82, color=ORANGE, edgecolor=EDGE, lw=0.25, zorder=2)
    ax.bar(ks, sl, width=0.82, bottom=sg, color=NAVY, edgecolor=EDGE, lw=0.25, zorder=2)
    ax.set_yscale("log")
    ax.set_xlim(0.2, 69.8)
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 69])
    ax.set_xlabel("Shared ecotypes", fontsize=8.0)
    ax.set_ylabel("Splicing variants (log)", fontsize=8.0)
    ax.grid(axis="y", color="#e6e6e6", ls="--", lw=0.6, zorder=0); ax.set_axisbelow(True); style(ax, 7.2)
    ax.legend(handles=[
        Patch(facecolor=ORANGE, edgecolor=EDGE, lw=0.5, label="Gain"),
        Patch(facecolor=NAVY, edgecolor=EDGE, lw=0.5, label="Loss"),
    ], loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, **LEG)

    alt_ex = [p for s, e in col_ex for p in (((s, 5472921), (5473149, e)) if s < 5472921 < 5473148 < e else ((s, e),))]
    inner = gs[1:3, 1:3].subgridspec(7, 1, height_ratios=[0.68, 0.56, 0.56, 0.56, 0.68, 0.68, 0.68], hspace=0.14)
    axes = [fig.add_subplot(inner[0, 0])] + [None] * 6
    for i in range(1, 7): axes[i] = fig.add_subplot(inner[i, 0], sharex=axes[0])
    for a in axes[:-1]: plt.setp(a.get_xticklabels(), visible=False)
    for gpos in (5472921, 5473146):
        for a in axes: a.axvline(gpos / 1000.0, color="#b8b8b8", ls=":", lw=0.75, zorder=0)

    ax_g = axes[0]
    for yi, (exs, col) in enumerate(((col_ex, NAVY), (alt_ex, SLATE))):
        ax_g.plot([exs[0][0] / 1000.0, exs[-1][1] / 1000.0], [yi, yi], color="#777777", lw=0.8, zorder=1)
        for s, e in exs:
            ax_g.add_patch(Rectangle((s / 1000.0, yi - 0.28), (e - s) / 1000.0, 0.56, facecolor=col, edgecolor=EDGE, lw=0.55, zorder=2))
    ax_g.set_yticks([0, 1], ["Col-CC", "Ler/Cvi-0"], fontsize=7.0); ax_g.set_ylim(-0.55, 1.55); ax_g.invert_yaxis()
    ax_g.tick_params(axis="y", length=0, pad=4); ax_g.tick_params(axis="x", length=0)
    for sp in ("top", "right", "left"): ax_g.spines[sp].set_visible(False)
    ax_g.spines["bottom"].set(color=EDGE, linewidth=0.75)
    ax_g.legend(handles=[
        Line2D([0], [0], marker="o", color="none", mfc=ORANGE, mec=EDGE, mew=0.6, ms=5.5, label="5'SS"),
        Line2D([0], [0], marker="o", color="none", mfc=GREEN, mec=EDGE, mew=0.6, ms=5.5, label="3'SS"),
    ], loc="upper center", bbox_to_anchor=(0.5, 1.42), ncol=2, **LEG)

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

    for idx, (ax_s, (lbl, preds)) in enumerate(zip(axes[4:7], surfs)):
        for kd, pos, sc in preds:
            if lo <= pos <= hi:
                ax_s.vlines(pos / 1000.0, 0, sc, color="#333333", lw=0.75, zorder=2)
                ax_s.scatter(pos / 1000.0, sc, s=17, color=ORANGE if kd == "donor" else GREEN, edgecolors=EDGE, lw=0.5, zorder=3)
        ax_s.set(ylim=(0, 1.08), yticks=[0.0, 0.5, 1.0]); ax_s.set_ylabel(lbl, fontsize=7.0); style(ax_s, 7.0)
        if idx < 2: ax_s.tick_params(axis="x", length=0)

    axes[-1].set_xlim(lo / 1000.0, hi / 1000.0)
    axes[-1].set_xlabel("OZ408683.1 (+, kb)", fontsize=8.0)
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
    elif cmd == "pg_stats": cmd_pg_stats(Path(sys.argv[2]))
    elif cmd == "plot": cmd_plot(Path(sys.argv[2]), Path(sys.argv[3]))
PYEOF
chmod +x "$ROOT/scripts/fig4.py"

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

write_pbs f4_01_prep.pbs f4_01_prep 32 48gb 12:00:00 <<'EOF'
[ -e "$ROOT/data/ref/arabidopsis.col-cc.fasta.gz" ] || ln -s "$BENCH_DIR/data/arabidopsis.col-cc.fasta.gz" "$ROOT/data/ref/arabidopsis.col-cc.fasta.gz"
[ -e "$ROOT/data/ref/arabidopsis.col-cc.gff3.gz" ] || ln -s "$BENCH_DIR/data/arabidopsis.col-cc.gff3.gz" "$ROOT/data/ref/arabidopsis.col-cc.gff3.gz"
[ -s "$ROOT/data/ref/Col-CC.fasta" ] || zcat "$ROOT/data/ref/arabidopsis.col-cc.fasta.gz" > "$ROOT/data/ref/Col-CC.fasta"
[ -s "$ROOT/data/ref/Col-CC.gff3" ] || zcat "$ROOT/data/ref/arabidopsis.col-cc.gff3.gz" > "$ROOT/data/ref/Col-CC.gff3"
[ -e "$ROOT/data/cvi/Cvi-0.fasta" ] || ln -s "$PG_FA_DIR/Cvi-0.fasta" "$ROOT/data/cvi/Cvi-0.fasta"
[ -e "$ROOT/data/cvi/Cvi-0.liftoff.gff3" ] || ln -s "$PG_GFF_DIR/Cvi-0.corr.Athaliana_447_Araport11.liftoff.gff3_polished" "$ROOT/data/cvi/Cvi-0.liftoff.gff3"

if [ ! -s "$ROOT/data/ler/Ler.fasta" ]; then
  curl -fL --retry 5 "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/900/660/825/GCA_900660825.1_Ler_0_v1/GCA_900660825.1_Ler_0_v1_genomic.fna.gz" \
    | gunzip -c > "$ROOT/data/ler/Ler.fasta"
fi
if [ ! -s "$ROOT/data/ler/Ler.liftoff.gff3_polished" ]; then
  liftoff -p 32 -copies -sc 0.90 -polish -g "$ROOT/data/ref/Col-CC.gff3" \
    -o "$ROOT/data/ler/Ler.liftoff.gff3" "$ROOT/data/ler/Ler.fasta" "$ROOT/data/ref/Col-CC.fasta"
fi

if [ ! -s "$MODEL" ]; then
  if [ -s "$BENCH_DIR/results/arabidopsis/surf_all.model" ]; then
    cp -f "$BENCH_DIR/results/arabidopsis/surf_all.model" "$MODEL"
  else
    "$SURF" --train "$ROOT/data/ref/Col-CC.fasta" -g "$ROOT/data/ref/Col-CC.gff3" -o "$MODEL"
  fi
fi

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
if [ ! -s "$ROOT/leafcutter2/col0_const/col0_const.junction_counts.const.gz" ]; then
  [ -s "$ROOT/data/ref/Col-CC.lc2.gtf" ] || "$PY" "$ROOT/scripts/fig4.py" gtf "$ROOT/data/ref/Col-CC.gff3" "$ROOT/data/ref/Col-CC.lc2.gtf"
  dl_srr SRR9113088 "$ROOT/data/rnaseq/col0"
fi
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

for pair in "col0:Col-0:$ROOT/data/ref/Col-CC.fasta:$ROOT/data/ref/Col-CC.lc2.gtf:SRR9113088" \
            "ler:Ler:$ROOT/data/ler/Ler.fasta:$ROOT/data/ler/Ler.lc2.gtf:SRR9113091 SRR9113092 SRR9113093" \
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
  -G "${fa}" -A "${gtf}" -l 20000 -C -gn gene_id -tn transcript_id -t transcript_type
echo "DONE f4_02_${tag}"
EOF
done

write_pbs f4_03_pangenome.pbs f4_03_pangenome 128 128gb 12:00:00 <<'EOF'
[ -s "$ROOT/surf_pred/pangenome/Col-CC.surf.bed" ] || "$SURF" "$ROOT/data/ref/Col-CC.fasta" --model "$MODEL" --threshold 0.5 -o "$ROOT/surf_pred/pangenome/Col-CC.surf.bed"
SJOBS="$TMPDIR/surf_jobs.txt"; JOBS="$TMPDIR/pg_jobs.txt"; : > "$SJOBS"; : > "$JOBS"
for fa in "$PG_FA_DIR"/*.fasta; do
  [[ "$fa" == *.fasta.1.fasta ]] && continue
  acc=$(basename "$fa" .fasta)
  [ "$acc" = "Col-0" ] && continue
  gff="$PG_GFF_DIR/${acc}.corr.Athaliana_447_Araport11.liftoff.gff3_polished"
  [ -s "$gff" ] && [ -s "$fa" ] || continue
  [ -s "$ROOT/pangenome_profile/per_acc/${acc}.variants.tsv" ] && continue
  bed="$ROOT/surf_pred/pangenome/${acc}.surf.bed"
  [ -s "$bed" ] || printf "%s\t%s\n" "$fa" "$bed" >> "$SJOBS"
  printf "%s\t%s\t%s\t%s\n" "$acc" "$fa" "$gff" "$bed" >> "$JOBS"
done
if [ ! -s "$ROOT/pangenome_profile/per_acc/Ler.variants.tsv" ]; then
  bed="$ROOT/surf_pred/pangenome/Ler.surf.bed"
  [ -s "$bed" ] || printf "%s\t%s\n" "$ROOT/data/ler/Ler.fasta" "$bed" >> "$SJOBS"
  printf "%s\t%s\t%s\t%s\n" Ler "$ROOT/data/ler/Ler.fasta" "$ROOT/data/ler/Ler.liftoff.gff3_polished" "$bed" >> "$JOBS"
fi
if [ -s "$SJOBS" ]; then
  RAYON_NUM_THREADS=32 xargs -a "$SJOBS" -P 4 -n 2 bash -c '"$0" "$2" --model "$1" --threshold 0.5 -o "$3"' "$SURF" "$MODEL"
fi
if [ -s "$JOBS" ]; then
  xargs -a "$JOBS" -P 32 -n 4 bash -c '"$0" "$1" pg_variants "$2" "$3" "$4" "$5" "$6"' "$PY" "$ROOT/scripts/fig4.py" "$ROOT"
fi
rm -f "$SJOBS" "$JOBS"
echo "DONE f4_03_pangenome"
EOF

write_pbs f4_04_figure4.pbs f4_04_figure4 64 64gb 06:00:00 <<'EOF'
for eco in Col-CC Ler Cvi-0; do
  case "$eco" in
    Col-CC) fa="$ROOT/data/ref/Col-CC.fasta" ;;
    Ler)    fa="$ROOT/data/ler/Ler.fasta" ;;
    Cvi-0)  fa="$ROOT/data/cvi/Cvi-0.fasta" ;;
  esac
  [ -s "$ROOT/surf_pred/ecotypes/${eco}.t001.surf.bed" ] || "$SURF" "$fa" --model "$MODEL" --threshold 0.01 -o "$ROOT/surf_pred/ecotypes/${eco}.t001.surf.bed"
done
[ -s "$ROOT/plots_data/pr_curves.json" ] || "$PY" "$ROOT/scripts/fig4.py" pr "$ROOT"

"$PY" "$ROOT/scripts/fig4.py" pg_stats "$ROOT"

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
extract_locus AT1G15910 "$ROOT/data/ref/Col-CC.fasta" "$ROOT/data/ref/Col-CC.gff3" "$ROOT/plots_data/loci/colcc_fdm1.gff3" "$ROOT/plots_data/loci/colcc_fdm1.t01.bed"
extract_locus AT1G15910 "$ROOT/data/ler/Ler.fasta" "$ROOT/data/ler/Ler.liftoff.gff3_polished" "$ROOT/plots_data/loci/ler_fdm1.gff3" "$ROOT/plots_data/loci/ler_fdm1.t01.bed"
extract_locus AT1G15910 "$ROOT/data/cvi/Cvi-0.fasta" "$ROOT/data/cvi/Cvi-0.liftoff.gff3" "$ROOT/plots_data/loci/cvi0_fdm1.gff3" "$ROOT/plots_data/loci/cvi0_fdm1.t01.bed"

zcat "$ROOT/leafcutter2/ler_const/ler_const.junction_counts.const.gz" | awk 'NR==1{print;next}{split($1,a,":");if(a[1]=="Chr1"&&a[2]+0>=5492000&&a[3]+0<=5497000)print}' > "$ROOT/plots_data/loci/ler_fdm1.lc2.tsv"
zcat "$ROOT/leafcutter2/cvi_const/cvi_const.junction_counts.const.gz" | awk 'NR==1{print;next}{split($1,a,":");if(a[1]=="Chr1"&&a[2]+0>=5509000&&a[3]+0<=5514000)print}' > "$ROOT/plots_data/loci/cvi0_fdm1.lc2.tsv"

if [ ! -s "$ROOT/plots_data/loci/colcc_fdm1.lc2.tsv" ]; then
  W="$TMPDIR/colcc_fdm1_rna"; COL_DIR="$ROOT/data/rnaseq/col0"; mkdir -p "$W" "$COL_DIR"
  samtools faidx "$ROOT/data/ref/Col-CC.fasta" OZ408683.1:5467500-5475500 | sed '1s/.*/>OZ408683.1/' > "$W/f.fa"
  hisat2-build -p 16 "$W/f.fa" "$W/idx" >/dev/null 2>&1
  if [ ! -s "$COL_DIR/SRR9113088_1.fastq.gz" ]; then
    prefetch --max-size 20G -O "$COL_DIR" SRR9113088 >/dev/null 2>&1
    fasterq-dump "$(find "$COL_DIR/SRR9113088" -maxdepth 1 -name 'SRR9113088*.sra*' | head -n1)" --split-files -e 16 -t "$W" -O "$W" -f >/dev/null 2>&1
    pigz -p 16 -c "$W/SRR9113088_1.fastq" > "$COL_DIR/SRR9113088_1.fastq.gz"
    pigz -p 16 -c "$W/SRR9113088_2.fastq" > "$COL_DIR/SRR9113088_2.fastq.gz"
    rm -rf "$COL_DIR/SRR9113088"
  fi
  hisat2 -p 32 --dta --no-unal -x "$W/idx" -1 "$COL_DIR/SRR9113088_1.fastq.gz" -2 "$COL_DIR/SRR9113088_2.fastq.gz" 2>/dev/null | samtools sort -@ 8 -o "$W/c.bam" -
  samtools index "$W/c.bam"
  "$PY" -c 'import sys,pysam;from collections import Counter;c=Counter()
for r in pysam.AlignmentFile(sys.argv[1],"rb").fetch():
  p=r.reference_start
  for op,ln in (r.cigartuples or []):
    if op==3: c[(p+5467499,p+ln+5467499)]+=1; p+=ln
    elif op in (0,2,7,8): p+=ln
open(sys.argv[2],"w").write("chrom SRR9113088\n"+"".join(f"OZ408683.1:{s}:{e}:clu_col_+:PR {n}\n" for (s,e),n in sorted(c.items())))' "$W/c.bam" "$ROOT/plots_data/loci/colcc_fdm1.lc2.tsv"
  rm -rf "$W"
fi

uv run --with matplotlib --with numpy python3 "$ROOT/scripts/fig4.py" plot "$ROOT" "$ROOT/plots_data/figure5.svg"
echo "DONE f4_04_figure4"
EOF

j1=$(qsub "$ROOT/pbs/f4_01_prep.pbs")
j2c0=$(qsub -W "depend=afterok:${j1}" "$ROOT/pbs/f4_02_col0.pbs")
j2a=$(qsub -W "depend=afterok:${j1}" "$ROOT/pbs/f4_02_ler.pbs")
j2b=$(qsub -W "depend=afterok:${j1}" "$ROOT/pbs/f4_02_cvi.pbs")
j3=$(qsub -W "depend=afterok:${j1}" "$ROOT/pbs/f4_03_pangenome.pbs")
j4=$(qsub -W "depend=afterok:${j2c0}:${j2a}:${j2b}:${j3}" "$ROOT/pbs/f4_04_figure4.pbs")
echo "Submitted Figure 5 end-to-end DAG: prep=$j1 col0=$j2c0 ler=$j2a cvi=$j2b pg=$j3 fig4=$j4"
