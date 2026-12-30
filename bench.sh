#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/data1/HS/261227-surf-figure3-bench}"
cd "$ROOT"

mkdir -p "$ROOT"/{data/splits,logs,pbs,scripts,results/{human,arabidopsis,rice,celegans,fly,svp},.uv_cache,.tmp}

if [ ! -x "$ROOT/time" ]; then
  cp -f /usr/bin/time "$ROOT/time"
  chmod +x "$ROOT/time"
fi

cat > "$ROOT/scripts/bench_common.py" <<"PYEOF"
from __future__ import annotations

import gzip

_RC = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(_RC)[::-1]


def load_fasta(path: str) -> dict[str, str]:
    opener = gzip.open if path.endswith(".gz") else open
    seqs: dict[str, str] = {}
    cur: str | None = None
    chunks: list[str] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(chunks).upper()
                cur = s[1:].split()[0]
                chunks = []
            else:
                chunks.append(s)
    if cur is not None:
        seqs[cur] = "".join(chunks).upper()
    return seqs
PYEOF

cat > "$ROOT/scripts/split_genomes.py" <<"PYEOF"
#!/usr/bin/env python3
from __future__ import annotations

import gzip
import os
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("ROOT", "/data1/HS/261227-surf-figure3-bench"))
DATA = ROOT / "data"
SPLITS = DATA / "splits"
TX_TYPES = {
    "mRNA",
    "lncRNA",
    "antisense_RNA",
    "tRNA",
    "snoRNA",
    "snRNA",
    "rRNA",
    "primary_transcript",
    "transcript",
}


def split_fasta(src: Path, target: str, out_in: Path, out_out: Path) -> None:
    with (
        gzip.open(src, "rt", encoding="utf-8") as fin,
        open(out_in, "wt", encoding="utf-8", newline="\n") as f_in,
        open(out_out, "wt", encoding="utf-8", newline="\n") as f_out,
    ):
        sink = None
        for line in fin:
            if line.startswith(">"):
                sink = f_in if line[1:].strip().split()[0] == target else f_out
            if sink is not None:
                sink.write(line)


def split_gff3(src: Path, target: str, out_in: Path, out_out: Path) -> None:
    with (
        gzip.open(src, "rt", encoding="utf-8") as fin,
        open(out_in, "wt", encoding="utf-8", newline="\n") as f_in,
        open(out_out, "wt", encoding="utf-8", newline="\n") as f_out,
    ):
        f_in.write("##gff-version 3\n")
        f_out.write("##gff-version 3\n")
        for line in fin:
            if line.startswith("##FASTA"):
                break
            if not line or line.startswith("#"):
                continue
            (f_in if line.split("\t", 1)[0] == target else f_out).write(line)


def parse_attrs(raw: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for item in raw.split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            attrs[k] = v
    return attrs


def write_representative_gff3(src: Path, out_path: Path) -> None:
    gene_tx: dict[str, list[str]] = defaultdict(list)
    cds_len: dict[str, int] = defaultdict(int)
    exon_len: dict[str, int] = defaultdict(int)
    tx_span: dict[str, int] = {}
    tx_order: dict[str, int] = {}
    idx = 0
    with gzip.open(src, "rt", encoding="utf-8") as fin:
        for line in fin:
            if line.startswith("##FASTA"):
                break
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) != 9:
                continue
            attrs = parse_attrs(cols[8])
            span = int(cols[4]) - int(cols[3]) + 1
            if cols[2] in TX_TYPES:
                tid = attrs.get("ID", "")
                gid = attrs.get("Parent", "")
                if tid and gid:
                    gene_tx[gid].append(tid)
                    tx_span[tid] = span
                    tx_order[tid] = idx
                    idx += 1
            elif cols[2] == "CDS":
                for parent in attrs.get("Parent", "").split(","):
                    cds_len[parent] += span
            elif cols[2] == "exon":
                for parent in attrs.get("Parent", "").split(","):
                    exon_len[parent] += span
    keep_tx = {
        max(ts, key=lambda t: (cds_len[t], exon_len[t], tx_span[t], -tx_order[t]))
        for ts in gene_tx.values()
    }
    with (
        gzip.open(src, "rt", encoding="utf-8") as fin,
        open(out_path, "wt", encoding="utf-8", newline="\n") as fout,
    ):
        fout.write("##gff-version 3\n")
        for line in fin:
            if line.startswith("##FASTA"):
                break
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) != 9:
                continue
            attrs = parse_attrs(cols[8])
            if (
                cols[2] == "gene"
                or (cols[2] in TX_TYPES and attrs.get("ID", "") in keep_tx)
                or (
                    cols[2] in ("exon", "CDS")
                    and any(p in keep_tx for p in attrs.get("Parent", "").split(","))
                )
            ):
                fout.write(line)


def main() -> None:
    SPLITS.mkdir(parents=True, exist_ok=True)
    split_fasta(
        DATA / "human.t2t-chm13v2.0.fasta.gz",
        "NC_060945.1",
        SPLITS / "human_chr21.fasta",
        SPLITS / "human_no21.fasta",
    )
    split_gff3(
        DATA / "human.t2t-chm13v2.0.gff3.gz",
        "NC_060945.1",
        SPLITS / "human_chr21.gff3",
        SPLITS / "human_no21.gff3",
    )
    split_fasta(
        DATA / "arabidopsis.col-cc.fasta.gz",
        "OZ408687.1",
        SPLITS / "arabidopsis_chr5.fasta",
        SPLITS / "arabidopsis_no5.fasta",
    )
    split_gff3(
        DATA / "arabidopsis.col-cc.gff3.gz",
        "OZ408687.1",
        SPLITS / "arabidopsis_chr5.gff3",
        SPLITS / "arabidopsis_no5.gff3",
    )
    write_representative_gff3(
        DATA / "arabidopsis.col-cc.gff3.gz", SPLITS / "arabidopsis_rep.gff3"
    )
    split_fasta(
        DATA / "rice.agis1.0.fasta.gz",
        "NC_089046.1",
        SPLITS / "rice_chr12.fasta",
        SPLITS / "rice_no12.fasta",
    )
    split_gff3(
        DATA / "rice.agis1.0.gff3.gz",
        "NC_089046.1",
        SPLITS / "rice_chr12.gff3",
        SPLITS / "rice_no12.gff3",
    )


if __name__ == "__main__":
    main()
PYEOF

cat > "$ROOT/scripts/eval_ig.py" <<"PYEOF"
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import bisect
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("ROOT", "/data1/HS/261227-surf-figure3-bench"))
sys.path.insert(0, str(ROOT / "surf/scripts"))
import accuracy


def load_gene_spans(
    gff: str | Path,
) -> dict[tuple[str, str], tuple[list[int], list[int]]]:
    raw: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    with accuracy.open_text(gff) as handle:
        for line in handle:
            if line.startswith("##FASTA"):
                break
            t = line.rstrip("\r\n")
            if not t or t.startswith("#"):
                continue
            f = t.split("\t")
            if len(f) == 9 and f[2] == "gene" and f[6] in ("+", "-"):
                s, e = int(f[3]), int(f[4])
                if 1 <= s <= e:
                    raw[(f[0], f[6])].append((s, e))
    out: dict[tuple[str, str], tuple[list[int], list[int]]] = {}
    for k, spans in raw.items():
        merged = accuracy.merge_spans(spans)
        out[k] = ([s for s, _ in merged], [e for _, e in merged])
    return out


def in_gene(
    spans: dict[tuple[str, str], tuple[list[int], list[int]]], site: accuracy.SiteKey
) -> bool:
    seqid, strand, _, s, e = site
    entry = spans.get((seqid, strand))
    if entry is None:
        return False
    starts, ends = entry
    i = bisect.bisect_right(starts, s) - 1
    return i >= 0 and e <= ends[i]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("-r", "--reference", required=True)
    p.add_argument("-q", "--query", required=True)
    p.add_argument("-f", "--fasta")
    args = p.parse_args()
    gene_spans = load_gene_spans(args.reference)
    ref_all, _ = accuracy.parse_splice_sites(args.reference)
    pred_all, _ = accuracy.parse_splice_sites(args.query)
    seqs = accuracy.read_fasta_seqs(args.fasta) if args.fasta else None
    ref_ig = {k for k in ref_all if in_gene(gene_spans, k)}
    pred_ig = {k: v for k, v in pred_all.items() if in_gene(gene_spans, k)}
    res = accuracy.evaluate(ref_ig, pred_ig, seqs=seqs)
    order = accuracy.BASE_ORDER + (
        accuracy.CANONICAL_ORDER if seqs is not None else ()
    )
    print(
        json.dumps(
            {
                "mode": "in_gene",
                "reference": {
                    "donors": sum(1 for k in ref_ig if k[2] == "donor"),
                    "acceptors": sum(1 for k in ref_ig if k[2] == "acceptor"),
                    "total_sites": len(ref_ig),
                },
                "query": {
                    "donors": sum(1 for k in pred_ig if k[2] == "donor"),
                    "acceptors": sum(1 for k in pred_ig if k[2] == "acceptor"),
                    "total_sites": len(pred_ig),
                },
                "metrics": {k: res[k].as_dict() for k in order},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF

cat > "$ROOT/scripts/bench_alphagenome_wg.py" <<"PYEOF"
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import dotenv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import load_fasta

WIN = 1048576
FLANK = 131072
CORE = WIN - 2 * FLANK


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=("v1", "v2"), required=True)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--bed", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--condition", default="UBERON:0000955")
    args = ap.parse_args()

    dotenv.load_dotenv(os.path.expanduser("~/.env"))
    api_key = os.environ.get("ALPHAGENOME_API_KEY", "")
    if not api_key:
        raise RuntimeError("ALPHAGENOME_API_KEY is not set in environment or ~/.env")

    if args.version == "v2":
        from alphagenome.models.v2 import dna_client as ag

        client = ag.create(api_key, timeout=60)

        def predict_fn(seq: str):
            return client.predict_sequence(
                seq,
                organism=ag.Organism.HOMO_SAPIENS,
                requested_outputs=[ag.OutputType.SPLICE_SITES],
                condition=args.condition,
            )
    else:
        from alphagenome.models.v1 import dna_client as ag

        client = ag.create(api_key, timeout=60)

        def predict_fn(seq: str):
            return client.predict_sequence(
                seq,
                organism=ag.Organism.HOMO_SAPIENS,
                requested_outputs=[ag.OutputType.SPLICE_SITES],
                ontology_terms=None,
            )

    genome = load_fasta(args.fasta)
    t0 = time.perf_counter()
    hits = 0
    n_calls = 0

    with open(args.bed, "wt", encoding="utf-8", newline="\n") as outf:
        for seqid, seq in sorted(genome.items()):
            clen = len(seq)
            padded = ("N" * FLANK) + seq + ("N" * FLANK)
            for core_s in range(0, clen, CORE):
                core_e = min(clen, core_s + CORE)
                vlen = core_e - core_s
                seg = padded[core_s : core_s + WIN]
                if len(seg) < WIN:
                    seg = seg + ("N" * (WIN - len(seg)))
                for attempt in range(5):
                    try:
                        out = predict_fn(seg)
                        break
                    except Exception as exc:
                        if attempt == 4:
                            raise
                        print(
                            f"retry {attempt + 1} at {seqid}:{core_s}: {exc}",
                            flush=True,
                        )
                        time.sleep(3 * (attempt + 1))
                n_calls += 1
                vals = np.asarray(
                    out.splice_sites.values[FLANK : FLANK + vlen, :4], dtype=np.float32
                )
                for col, kind, strand in (
                    (0, "donor", "+"),
                    (1, "acceptor", "+"),
                    (2, "donor", "-"),
                    (3, "acceptor", "-"),
                ):
                    pos_arr = np.nonzero(vals[:, col] >= args.threshold)[0]
                    for p_rel in pos_arr:
                        sc = float(vals[p_rel, col])
                        p0 = core_s + int(p_rel)
                        if (strand == "+" and kind == "donor") or (
                            strand == "-" and kind == "acceptor"
                        ):
                            bs, be = p0 + 1, p0 + 3
                        else:
                            bs, be = p0 - 2, p0
                        if 0 <= bs and be <= clen:
                            outf.write(
                                f"{seqid}\t{bs}\t{be}\t{kind}\t{sc:.6f}\t{strand}\n"
                            )
                            hits += 1
                if n_calls % 10 == 0:
                    print(
                        f"[{args.version}] {seqid} {core_e:,}/{clen:,} bp, calls={n_calls}, hits={hits}",
                        flush=True,
                    )

    elapsed = time.perf_counter() - t0
    meta = {
        "model": f"AlphaGenome {args.version}",
        "calls": n_calls,
        "elapsed_sec": elapsed,
        "hits": hits,
        "threshold": args.threshold,
    }
    with open(args.meta, "wt", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
PYEOF

cat > "$ROOT/scripts/bench_openspliceai_wg.py" <<"PYEOF"
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import load_fasta, revcomp

CONTEXT = 10000
HALF_CTX = CONTEXT // 2
CHUNK = 5000
W_10K = np.asarray([11, 11, 11, 11, 11, 11, 11, 11, 21, 21, 21, 21, 41, 41, 41, 41])
AR_10K = np.asarray([1, 1, 1, 1, 4, 4, 4, 4, 10, 10, 10, 10, 25, 25, 25, 25])
BASE_MAP = np.zeros((256, 4), dtype=np.float32)
for ch, idx in (
    ("A", 0),
    ("C", 1),
    ("G", 2),
    ("T", 3),
    ("a", 0),
    ("c", 1),
    ("g", 2),
    ("t", 3),
):
    BASE_MAP[ord(ch), idx] = 1.0


class ResidualUnit(nn.Module):
    def __init__(self, l, w, ar):
        super().__init__()
        self.batchnorm1 = nn.BatchNorm1d(l)
        self.batchnorm2 = nn.BatchNorm1d(l)
        self.relu1 = nn.LeakyReLU(0.1)
        self.relu2 = nn.LeakyReLU(0.1)
        self.conv1 = nn.Conv1d(l, l, w, dilation=ar, padding=(w - 1) * ar // 2)
        self.conv2 = nn.Conv1d(l, l, w, dilation=ar, padding=(w - 1) * ar // 2)

    def forward(self, x, y):
        out = self.conv1(self.relu1(self.batchnorm1(x)))
        out = self.conv2(self.relu2(self.batchnorm2(out)))
        return x + out, y


class Skip(nn.Module):
    def __init__(self, l):
        super().__init__()
        self.conv = nn.Conv1d(l, l, 1)

    def forward(self, x, y):
        return x, self.conv(x) + y


class Cropping1D(nn.Module):
    def __init__(self, cropping):
        super().__init__()
        self.cropping = cropping

    def forward(self, x):
        return (
            x[:, :, self.cropping[0] : -self.cropping[1]]
            if self.cropping[1] > 0
            else x[:, :, self.cropping[0] :]
        )


class SpliceAI(nn.Module):
    def __init__(self, l, w, ar):
        super().__init__()
        self.initial_conv = nn.Conv1d(4, l, 1)
        self.initial_skip = Skip(l)
        self.residual_units = nn.ModuleList()
        for i, (wi, ri) in enumerate(zip(w, ar)):
            self.residual_units.append(ResidualUnit(l, int(wi), int(ri)))
            if (i + 1) % 4 == 0:
                self.residual_units.append(Skip(l))
        self.final_conv = nn.Conv1d(l, 3, 1)
        cl = int(2 * np.sum(ar * (w - 1)))
        self.crop = Cropping1D((cl // 2, cl // 2))

    def forward(self, x):
        x = self.initial_conv(x)
        x, skip = self.initial_skip(x, 0)
        for m in self.residual_units:
            x, skip = m(x, skip)
        return F.softmax(self.final_conv(self.crop(skip)), dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--bed", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    files = sorted(glob.glob(os.path.join(args.model_dir, "*.pt")))
    models = []
    for f in files:
        m = SpliceAI(32, W_10K, AR_10K)
        m.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        m.eval()
        models.append(m)
    print(f"Loaded {len(models)} OpenSpliceAI models", flush=True)

    def flush_osai(batch_x, batch_m, seqid, strand, clen, outf):
        written = 0
        x = torch.from_numpy(np.stack(batch_x, axis=0))
        y_sum = None
        for m in models:
            p = m(x).numpy()
            y_sum = p if y_sum is None else (y_sum + p)
        y_avg = y_sum / len(models)
        for idx, (off, vlen) in enumerate(batch_m):
            probs = y_avg[idx, :, :vlen]
            for col, kind in ((1, "acceptor"), (2, "donor")):
                pos_arr = np.nonzero(probs[col] >= args.threshold)[0]
                for p_rel in pos_arr:
                    sc = float(probs[col, p_rel])
                    p0 = off + int(p_rel)
                    if strand == "+":
                        bs, be = (
                            (p0 + 1, p0 + 3) if kind == "donor" else (p0 - 2, p0)
                        )
                    else:
                        g0 = clen - 1 - p0
                        bs, be = (
                            (g0 - 2, g0) if kind == "donor" else (g0 + 1, g0 + 3)
                        )
                    if 0 <= bs and be <= clen:
                        outf.write(
                            f"{seqid}\t{bs}\t{be}\t{kind}\t{sc:.6f}\t{strand}\n"
                        )
                        written += 1
        batch_x.clear()
        batch_m.clear()
        return written

    genome = load_fasta(args.fasta)
    t0 = time.perf_counter()
    hits = 0
    with open(args.bed, "w") as outf, torch.no_grad():
        for seqid, seq in sorted(genome.items()):
            clen = len(seq)
            for strand in ("+", "-"):
                s_use = seq if strand == "+" else revcomp(seq)
                padded = ("N" * HALF_CTX) + s_use + ("N" * HALF_CTX)
                batch_x, batch_m = [], []
                for s in range(0, clen, CHUNK):
                    seg = padded[s : s + CHUNK + CONTEXT]
                    if len(seg) < CHUNK + CONTEXT:
                        seg = seg + "N" * (CHUNK + CONTEXT - len(seg))
                    arr = np.frombuffer(seg.encode("ascii"), dtype=np.uint8)
                    batch_x.append(BASE_MAP[arr].T)
                    batch_m.append((s, min(CHUNK, clen - s)))
                    if len(batch_x) >= args.batch:
                        hits += flush_osai(batch_x, batch_m, seqid, strand, clen, outf)
                if batch_x:
                    hits += flush_osai(batch_x, batch_m, seqid, strand, clen, outf)
    elapsed = time.perf_counter() - t0
    meta = {
        "model": "OpenSpliceAI (Arabidopsis 10k)",
        "threads": args.threads,
        "elapsed_sec": elapsed,
        "hits": hits,
    }
    with open(args.meta, "w") as mf:
        json.dump(meta, mf, indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
PYEOF

cat > "$ROOT/scripts/bench_smsplice_wg.py" <<"PYEOF"
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("ROOT", "/data1/HS/261227-surf-figure3-bench")
sys.path.insert(0, os.path.join(ROOT, "models/SMsplice"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import SMsplice as sm
from bench_common import load_fasta, revcomp

_G = {}


def _init_worker(organism: str) -> None:
    pdir = os.path.join(ROOT, "models/SMsplice/organism_parameters", organism)
    mdir = os.path.join(ROOT, "models/SMsplice/maxEnt_models", organism) + "/"
    transitions = np.load(os.path.join(pdir, "transitions.npy"))
    pIL = np.log2(np.load(os.path.join(pdir, "pIL.npy")) + 1e-300)
    pELF = np.log2(np.load(os.path.join(pdir, "pELF.npy")) + 1e-300)
    pELM = np.log2(np.load(os.path.join(pdir, "pELM.npy")) + 1e-300)
    pELL = np.log2(np.load(os.path.join(pdir, "pELL.npy")) + 1e-300)
    sre_exon = np.load(os.path.join(pdir, "sreScores_exon.npy"))
    sre_intron = np.load(os.path.join(pdir, "sreScores_intron.npy"))
    _G.update(
        mdir=mdir,
        transitions=transitions,
        pIL=pIL,
        pELF=pELF,
        pELM=pELM,
        pELL=pELL,
        sre_exon=sre_exon,
        sre_intron=sre_intron,
    )


def _viterbi_single_vec(seq: str) -> tuple[np.ndarray, np.ndarray]:
    L = len(seq)
    if L < 100:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    clean = seq.lower()
    if any(ch not in "acgt" for ch in clean):
        clean = "".join(ch if ch in "acgt" else "a" for ch in clean)

    mdir = _G["mdir"]
    sre_e = _G["sre_exon"]
    sre_i = _G["sre_intron"]
    ex = np.log(
        np.maximum(np.asarray(sm.sreScores_single(clean, sre_e, 6), dtype=np.float64), 1e-300)
    )[None, :]
    ix = np.log(
        np.maximum(np.asarray(sm.sreScores_single(clean, sre_i, 6), dtype=np.float64), 1e-300)
    )[None, :]
    em5, em3 = sm.score_sequences(
        [clean],
        ex,
        ex,
        ix,
        ix,
        k=6,
        sreEffect5_exon=80,
        sreEffect5_intron=80,
        sreEffect3_exon=80,
        sreEffect3_intron=80,
        meDir=mdir,
    )
    e5 = np.log2(np.maximum(em5[0], 1e-300))
    e3 = np.log2(np.maximum(em3[0], 1e-300))
    e5[em5[0] <= 0] = -1e18
    e3[em3[0] <= 0] = -1e18

    tr = _G["transitions"]
    pME = float(np.log2(max(tr[0], 1e-300)))
    p1E = float(np.log2(max(1.0 - tr[0], 1e-300)))
    pEE = float(np.log2(max(tr[1], 1e-300)))
    pEO = float(np.log2(max(1.0 - tr[1], 1e-300)))
    pIL = _G["pIL"]
    pELF = _G["pELF"]
    pELM = _G["pELM"]
    pELL = _G["pELL"]

    pELM_rev = pELM[:L][::-1]
    pIL_rev = pIL[:L][::-1]

    Five = np.full(L, -1e18, dtype=np.float64)
    Three = np.full(L, -1e18, dtype=np.float64)
    tb5 = np.zeros(L, dtype=np.int32)
    tb3 = np.zeros(L, dtype=np.int32)

    for t in range(1, L):
        best5 = pELF[t - 1]
        best_d5 = 0
        if t >= 2:
            cand5 = pEE + Three[: t - 1] + pELM_rev[L - (t - 1) :]
            j5 = int(np.argmax(cand5))
            if cand5[j5] > best5:
                best5 = float(cand5[j5])
                best_d5 = (t - 1) - j5
        Five[t] = best5 + e5[t]
        tb5[t] = best_d5

        if t >= 2:
            cand3 = Five[: t - 1] + pIL_rev[L - (t - 1) :]
            j3 = int(np.argmax(cand3))
            Three[t] = float(cand3[j3]) + e3[t]
            tb3[t] = (t - 1) - j3

    es = p1E + float(pELL[min(L - 1, len(pELL) - 1)])
    idx_i = np.arange(1, L - 1, dtype=np.int32)
    if len(idx_i) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    end_scores = pME + Three[idx_i] + pEO + pELL[L - idx_i - 2]
    best_pos = int(np.argmax(end_scores))
    best_ll = float(end_scores[best_pos])
    if es > best_ll:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    donors, acceptors = [], []
    cur = int(idx_i[best_pos])
    while cur > 0:
        acceptors.append(cur)
        d3 = int(tb3[cur])
        if d3 <= 0:
            break
        cur -= d3 + 1
        if cur <= 0:
            break
        donors.append(cur)
        d5 = int(tb5[cur])
        if d5 <= 0:
            break
        cur -= d5 + 1
    return np.asarray(donors, dtype=np.int32), np.asarray(acceptors, dtype=np.int32)


def _run_chunk(task: tuple[str, str, int, int, int, int, str]) -> list[str]:
    seqid, strand, clen, core_s, core_e, flank_l, seg = task
    donors, acceptors = _viterbi_single_vec(seg)
    vlen = core_e - core_s
    out = []
    for p in donors:
        rel = int(p) - flank_l
        if 0 <= rel < vlen:
            p0 = core_s + rel
            if strand == "+":
                bs, be = p0, p0 + 2
            else:
                g0 = clen - 1 - p0
                bs, be = g0 - 1, g0 + 1
            if 0 <= bs and be <= clen:
                out.append(f"{seqid}\t{bs}\t{be}\tdonor\t1.000000\t{strand}\n")
    for p in acceptors:
        rel = int(p) - flank_l
        if 0 <= rel < vlen:
            p0 = core_s + rel
            if strand == "+":
                bs, be = p0 - 1, p0 + 1
            else:
                g0 = clen - 1 - p0
                bs, be = g0, g0 + 2
            if 0 <= bs and be <= clen:
                out.append(f"{seqid}\t{bs}\t{be}\tacceptor\t1.000000\t{strand}\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--organism", choices=("human", "arabidopsis"), required=True)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--bed", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=12000)
    ap.add_argument("--flank", type=int, default=2000)
    args = ap.parse_args()

    genome = load_fasta(args.fasta)
    tasks = []
    for seqid, seq in sorted(genome.items()):
        clen = len(seq)
        for strand in ("+", "-"):
            s_use = seq if strand == "+" else revcomp(seq)
            for core_s in range(0, clen, args.chunk):
                core_e = min(clen, core_s + args.chunk)
                w_s = max(0, core_s - args.flank)
                w_e = min(clen, core_e + args.flank)
                seg = s_use[w_s:w_e]
                if seg.count("N") > 0.9 * len(seg):
                    continue
                tasks.append((seqid, strand, clen, core_s, core_e, core_s - w_s, seg))

    t0 = time.perf_counter()
    hits = 0
    with (
        mp.Pool(
            processes=args.threads, initializer=_init_worker, initargs=(args.organism,)
        ) as pool,
        open(args.bed, "wt", encoding="utf-8", newline="\n") as outf,
    ):
        for lines in pool.imap_unordered(_run_chunk, tasks, chunksize=8):
            for ln in lines:
                outf.write(ln)
                hits += 1
    elapsed = time.perf_counter() - t0
    meta = {
        "model": f"SMsplice ({args.organism})",
        "threads": args.threads,
        "chunks": len(tasks),
        "elapsed_sec": elapsed,
        "hits": hits,
    }
    with open(args.meta, "wt", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
PYEOF

cat > "$ROOT/scripts/bench_spliceai1_wg.py" <<"PYEOF"
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.resources as ir
import json
import os
import sys
import time

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import load_fasta, revcomp

CONTEXT = 10000
HALF_CTX = CONTEXT // 2
CHUNK = 5000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--bed", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    import tensorflow as tf
    from keras.models import load_model
    from spliceai.utils import one_hot_encode

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(4)

    pkg = ir.files("spliceai")
    models = [
        load_model(str(pkg.joinpath(f"models/spliceai{i}.h5")), compile=False)
        for i in range(1, 6)
    ]
    genome = load_fasta(args.fasta)

    def flush_sai1(batch_x, batch_m, seqid, strand, clen, outf):
        written = 0
        x = np.stack(batch_x, axis=0)
        y_sum = None
        for m in models:
            p = m(x, training=False).numpy()
            y_sum = p if y_sum is None else (y_sum + p)
        y_avg = y_sum / len(models)
        for idx, (off, vlen) in enumerate(batch_m):
            probs = y_avg[idx, :vlen]
            for col, kind in ((1, "acceptor"), (2, "donor")):
                pos_arr = np.nonzero(probs[:, col] >= args.threshold)[0]
                for p_rel in pos_arr:
                    sc = float(probs[p_rel, col])
                    p0 = off + int(p_rel)
                    if strand == "+":
                        bs, be = (
                            (p0 + 1, p0 + 3) if kind == "donor" else (p0 - 2, p0)
                        )
                    else:
                        g0 = clen - 1 - p0
                        bs, be = (
                            (g0 - 2, g0) if kind == "donor" else (g0 + 1, g0 + 3)
                        )
                    if 0 <= bs and be <= clen:
                        outf.write(
                            f"{seqid}\t{bs}\t{be}\t{kind}\t{sc:.6f}\t{strand}\n"
                        )
                        written += 1
        batch_x.clear()
        batch_m.clear()
        return written

    t0 = time.perf_counter()
    hits = 0
    with open(args.bed, "w") as outf:
        for seqid, seq in sorted(genome.items()):
            clen = len(seq)
            for strand in ("+", "-"):
                s_use = seq if strand == "+" else revcomp(seq)
                padded = ("N" * HALF_CTX) + s_use + ("N" * HALF_CTX)
                starts = list(range(0, clen, CHUNK))
                batch_x = []
                batch_m = []
                for s in starts:
                    seg = padded[s : s + CHUNK + CONTEXT]
                    if len(seg) < CHUNK + CONTEXT:
                        seg = seg + "N" * (CHUNK + CONTEXT - len(seg))
                    batch_x.append(one_hot_encode(seg))
                    batch_m.append((s, min(CHUNK, clen - s)))
                    if len(batch_x) >= args.batch:
                        hits += flush_sai1(batch_x, batch_m, seqid, strand, clen, outf)
                if batch_x:
                    hits += flush_sai1(batch_x, batch_m, seqid, strand, clen, outf)
    elapsed = time.perf_counter() - t0
    meta = {
        "model": "SpliceAI 1",
        "threads": args.threads,
        "elapsed_sec": elapsed,
        "hits": hits,
    }
    with open(args.meta, "w") as mf:
        json.dump(meta, mf, indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
PYEOF

cat > "$ROOT/scripts/bench_spliceai2_wg.py" <<"PYEOF"
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import load_fasta, revcomp
from spliceai2.model import SpliceAI2

BASE_MAP = np.zeros((256, 4), dtype=np.float32)
BASE_MAP[ord("A"), 0] = 1.0
BASE_MAP[ord("C"), 1] = 1.0
BASE_MAP[ord("G"), 2] = 1.0
BASE_MAP[ord("T"), 3] = 1.0
BASE_MAP[ord("a"), 0] = 1.0
BASE_MAP[ord("c"), 1] = 1.0
BASE_MAP[ord("g"), 2] = 1.0
BASE_MAP[ord("t"), 3] = 1.0


def encode_seq(seq: str) -> np.ndarray:
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    x = np.zeros((14, len(arr)), dtype=np.float32)
    x[:4, :] = BASE_MAP[arr].T
    x[4, :] = 1.0
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--model-dirs", nargs="+", required=True)
    ap.add_argument("--bed", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--in-len", type=int, default=196608)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    models = [
        SpliceAI2.load_from_checkpoint(
            os.path.join(d, "model.ckpt"), map_location="cpu"
        ).eval()
        for d in args.model_dirs
    ]
    crop = int(models[0]._crop_len)
    half_crop = crop // 2
    out_len = args.in_len - crop
    print(
        f"SpliceAI2 loaded: n_models={len(models)} in_len={args.in_len} crop={crop} out_len={out_len}",
        flush=True,
    )

    genome = load_fasta(args.fasta)
    t0 = time.perf_counter()
    hits = 0
    with open(args.bed, "w") as outf, torch.no_grad():
        for seqid, seq in sorted(genome.items()):
            clen = len(seq)
            for strand in ("+", "-"):
                s_use = seq if strand == "+" else revcomp(seq)
                padded = ("N" * half_crop) + s_use + ("N" * half_crop)
                for s in range(0, clen, out_len):
                    seg = padded[s : s + args.in_len]
                    if len(seg) < args.in_len:
                        seg = seg + "N" * (args.in_len - len(seg))
                    x = torch.from_numpy(encode_seq(seg)).unsqueeze(0)
                    y_sum = None
                    for m in models:
                        p = m.forward_1d(m.forward(x)).sigmoid()[0].numpy()
                        y_sum = p if y_sum is None else (y_sum + p)
                    probs = y_sum / len(models)
                    vlen = min(out_len, clen - s)
                    for col, kind in ((0, "donor"), (1, "acceptor")):
                        pos_arr = np.nonzero(probs[col, :vlen] >= args.threshold)[0]
                        for p_rel in pos_arr:
                            sc = float(probs[col, p_rel])
                            p0 = s + int(p_rel)
                            if strand == "+":
                                bs, be = (
                                    (p0, p0 + 2)
                                    if kind == "donor"
                                    else (p0 - 1, p0 + 1)
                                )
                            else:
                                g0 = clen - 1 - p0
                                bs, be = (
                                    (g0 - 1, g0 + 1)
                                    if kind == "donor"
                                    else (g0, g0 + 2)
                                )
                            if 0 <= bs and be <= clen:
                                outf.write(
                                    f"{seqid}\t{bs}\t{be}\t{kind}\t{sc:.6f}\t{strand}\n"
                                )
                                hits += 1
    elapsed = time.perf_counter() - t0
    meta = {
        "model": "SpliceAI 2",
        "threads": args.threads,
        "elapsed_sec": elapsed,
        "hits": hits,
        "crop": crop,
    }
    with open(args.meta, "w") as mf:
        json.dump(meta, mf, indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
PYEOF

cat > "$ROOT/scripts/summarize_bench.py" <<"PYEOF"
#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import pathlib
import re

ROOT = pathlib.Path(os.environ.get("ROOT", "/data1/HS/261227-surf-figure3-bench"))
RES = ROOT / "results"

BENCHMARK_MODELS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "arabidopsis",
        (
            "openspliceai",
            "smsplice",
            "surf_all_pred5",
            "surf_chr5_self",
            "surf_no5_pred5",
        ),
    ),
    (
        "human",
        (
            "alphagenome1",
            "alphagenome2",
            "smsplice",
            "spliceai1",
            "spliceai2",
            "surf_all_pred21",
            "surf_chr21_self",
            "surf_no21_pred21",
        ),
    ),
    (
        "rice",
        (
            "openspliceai",
            "smsplice",
            "surf_all_pred12",
            "surf_at_zeroshot",
            "surf_chr12_self",
            "surf_no12_pred12",
        ),
    ),
)

TRAINING_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("At", "arabidopsis/surf_all_train.time.txt", "64"),
    ("Os", "rice/surf_all_train.time.txt", "64"),
    ("Ce", "celegans/surf_all_train.time.txt", "64"),
    ("Dm", "fly/surf_all_train.time.txt", "64"),
    ("Hs", "human/surf_all_train.time.txt", "80"),
)

HEADER = (
    "task",
    "model",
    "mode",
    "f1",
    "precision",
    "recall",
    "pr_auc",
    "donor_f1",
    "acceptor_f1",
    "cores",
    "wall_time",
    "cpu_sec",
    "max_rss_mb",
)

TRAIN_HEADER = ("species", "cores", "wall_time", "cpu_sec", "max_rss_mb")


def model_cores(task: str, model: str) -> str:
    if model.startswith("alphagenome"):
        return "api"
    return "80" if task == "human" else "64"


def parse_gnu_time(path: pathlib.Path) -> tuple[str, str, str]:
    if not path.exists() or path.stat().st_size == 0:
        return ("NaN", "NaN", "NaN")
    txt = path.read_text(encoding="utf-8", errors="replace")
    m_wall = re.search(r"Elapsed \(wall clock\) time.*?:\s*([0-9:.]+)", txt)
    m_user = re.search(r"User time \(seconds\):\s*([0-9.]+)", txt)
    m_sys = re.search(r"System time \(seconds\):\s*([0-9.]+)", txt)
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", txt)
    wall = m_wall.group(1) if m_wall else "NaN"
    cpu = (
        f"{float(m_user.group(1)) + float(m_sys.group(1)):.2f}"
        if (m_user and m_sys)
        else "NaN"
    )
    rss = f"{int(m_rss.group(1)) / 1024.0:.1f}" if m_rss else "NaN"
    return (wall, cpu, rss)


def fmt(val: float | None) -> str:
    return "NaN" if val is None else f"{val:.4f}"


def main() -> None:
    rows: list[tuple[str, ...]] = [HEADER]
    for task, models in BENCHMARK_MODELS:
        for model in models:
            cores = model_cores(task, model)
            for mode, suffix in (("wg", ".acc.json"), ("ig", ".ig.acc.json")):
                jpath = RES / task / f"{model}{suffix}"
                if not jpath.exists():
                    rows.append(
                        (task, model, mode, *("NaN",) * 6, cores, *("NaN",) * 3)
                    )
                    continue
                data = json.loads(jpath.read_text(encoding="utf-8"))
                m = data.get("metrics", {})
                ov, dn, ac = (
                    m.get("overall", {}),
                    m.get("donor", {}),
                    m.get("acceptor", {}),
                )
                wall, cpu, rss = parse_gnu_time(RES / task / f"{model}.time.txt")
                rows.append(
                    (
                        task,
                        model,
                        mode,
                        fmt(ov.get("f1")),
                        fmt(ov.get("precision")),
                        fmt(ov.get("recall")),
                        fmt(ov.get("pr_auc")),
                        fmt(dn.get("f1")),
                        fmt(ac.get("f1")),
                        cores,
                        wall,
                        cpu,
                        rss,
                    )
                )

    out_csv = RES / "splice_benchmark_results.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)
    print(out_csv.read_text(encoding="utf-8"))

    train_rows: list[tuple[str, ...]] = [TRAIN_HEADER]
    for sp, rel, cores in TRAINING_TARGETS:
        wall, cpu, rss = parse_gnu_time(RES / rel)
        train_rows.append((sp, cores, wall, cpu, rss))

    train_csv = RES / "training_time.csv"
    with train_csv.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(train_rows)
    print(train_csv.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
PYEOF

chmod +x "$ROOT/scripts/"*.py

export PATH="/home/hyunsu.lim/.cargo/bin:$PATH"
cargo build --release --manifest-path "$ROOT/surf/Cargo.toml"

PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
ROOT="$ROOT" "$PY_EVAL" "$ROOT/scripts/split_genomes.py"

cat > "$ROOT/pbs/01a_hs_surf_21_no21.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_01a_hs1
#PBS -q workq
#PBS -l select=1:ncpus=80:mem=48gb
#PBS -l walltime=72:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_01a_hs1.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export ROOT
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=80
mkdir -p "$TMPDIR" "$ROOT/results/human" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
RES="$ROOT/results/human"
SPL="$ROOT/data/splits"
C21_FA="$SPL/human_chr21.fasta"
C21_GFF="$SPL/human_chr21.gff3"

eval_both() {
  local name="$1" bed="$2"
  "$PY_EVAL" "$ACC" -r "$C21_GFF" -q "$bed" -f "$C21_FA" --format json > "$RES/${name}.acc.json"
  "$PY_EVAL" "$IG" -r "$C21_GFF" -q "$bed" -f "$C21_FA" > "$RES/${name}.ig.acc.json"
}

"$TIME_BIN" -v -o "$RES/surf_chr21_train.time.txt" "$SURF" --train "$C21_FA" -g "$C21_GFF" -o "$RES/surf_chr21.model"
"$TIME_BIN" -v -o "$RES/surf_chr21_self.time.txt" "$SURF" "$C21_FA" --model "$RES/surf_chr21.model" -o "$RES/surf_chr21_self.bed"
eval_both "surf_chr21_self" "$RES/surf_chr21_self.bed"

"$TIME_BIN" -v -o "$RES/surf_no21_train.time.txt" "$SURF" --train "$SPL/human_no21.fasta" -g "$SPL/human_no21.gff3" -o "$RES/surf_no21.model"
"$TIME_BIN" -v -o "$RES/surf_no21_pred21.time.txt" "$SURF" "$C21_FA" --model "$RES/surf_no21.model" -o "$RES/surf_no21_pred21.bed"
eval_both "surf_no21_pred21" "$RES/surf_no21_pred21.bed"
echo "DONE 01a_hs_surf_21_no21"
PBSEOF

cat > "$ROOT/pbs/01b_hs_surf_all.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_01b_hsall
#PBS -q workq
#PBS -l select=1:ncpus=80:mem=48gb
#PBS -l walltime=72:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_01b_hsall.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export ROOT
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=80
mkdir -p "$TMPDIR" "$ROOT/results/human" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
RES="$ROOT/results/human"
SPL="$ROOT/data/splits"
HS_FA="$ROOT/data/human.t2t-chm13v2.0.fasta.gz"
HS_GFF="$ROOT/data/human.t2t-chm13v2.0.gff3.gz"
C21_FA="$SPL/human_chr21.fasta"
C21_GFF="$SPL/human_chr21.gff3"

"$TIME_BIN" -v -o "$RES/surf_all_train.time.txt" "$SURF" --train "$HS_FA" -g "$HS_GFF" -o "$RES/surf_all.model"
"$TIME_BIN" -v -o "$RES/surf_all_pred21.time.txt" "$SURF" "$C21_FA" --model "$RES/surf_all.model" -o "$RES/surf_all_pred21.bed"
"$PY_EVAL" "$ACC" -r "$C21_GFF" -q "$RES/surf_all_pred21.bed" -f "$C21_FA" --format json > "$RES/surf_all_pred21.acc.json"
"$PY_EVAL" "$IG" -r "$C21_GFF" -q "$RES/surf_all_pred21.bed" -f "$C21_FA" > "$RES/surf_all_pred21.ig.acc.json"
echo "DONE 01b_hs_surf_all"
PBSEOF

cat > "$ROOT/pbs/01c_hs_competitors.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_01c_hscomp
#PBS -q workq
#PBS -l select=1:ncpus=80:mem=128gb
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_01c_hscomp.log

set -euo pipefail
export PATH="/home/hyunsu.lim/.local/bin:$PATH"
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export ROOT
export UV_CACHE_DIR="$ROOT/.uv_cache"
export TMPDIR="$ROOT/.tmp"
mkdir -p "$TMPDIR" "$ROOT/results/human" "$ROOT/logs"
TIME_BIN="$ROOT/time"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
PY_SAI="/data1/HS/micromamba/envs/spliceai/bin/python"
PY_SM="/data1/HS/micromamba/envs/smsplice/bin/python"
RES="$ROOT/results/human"
SPL="$ROOT/data/splits"
C21_FA="$SPL/human_chr21.fasta"
C21_GFF="$SPL/human_chr21.gff3"

eval_both() {
  local name="$1" bed="$2"
  "$PY_EVAL" "$ACC" -r "$C21_GFF" -q "$bed" -f "$C21_FA" --format json > "$RES/${name}.acc.json"
  "$PY_EVAL" "$IG" -r "$C21_GFF" -q "$bed" -f "$C21_FA" > "$RES/${name}.ig.acc.json"
}

"$TIME_BIN" -v -o "$RES/alphagenome1.time.txt" \
  uv run --python 3.12 --with "alphagenome>=2.1.0" --with python-dotenv python3 "$ROOT/scripts/bench_alphagenome_wg.py" \
    --version v1 --fasta "$C21_FA" --bed "$RES/alphagenome1.bed" --meta "$RES/alphagenome1.meta.json" --threshold 0.5
eval_both "alphagenome1" "$RES/alphagenome1.bed"

"$TIME_BIN" -v -o "$RES/alphagenome2.time.txt" \
  uv run --python 3.12 --with "alphagenome>=2.1.0" --with python-dotenv python3 "$ROOT/scripts/bench_alphagenome_wg.py" \
    --version v2 --fasta "$C21_FA" --bed "$RES/alphagenome2.bed" --meta "$RES/alphagenome2.meta.json" --threshold 0.5
eval_both "alphagenome2" "$RES/alphagenome2.bed"

"$TIME_BIN" -v -o "$RES/smsplice.time.txt" \
  "$PY_SM" "$ROOT/scripts/bench_smsplice_wg.py" \
    --organism human --fasta "$C21_FA" --bed "$RES/smsplice.bed" --meta "$RES/smsplice.meta.json" --threads 80
eval_both "smsplice" "$RES/smsplice.bed"

"$TIME_BIN" -v -o "$RES/spliceai1.time.txt" \
  "$PY_SAI" "$ROOT/scripts/bench_spliceai1_wg.py" \
    --fasta "$C21_FA" --bed "$RES/spliceai1.bed" --meta "$RES/spliceai1.meta.json" --threads 80 --batch 64 --threshold 0.5
eval_both "spliceai1" "$RES/spliceai1.bed"

MDIR="$ROOT/models/spliceai2"
"$TIME_BIN" -v -o "$RES/spliceai2.time.txt" \
  uv run --python 3.12 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match --with spliceai2 python3 "$ROOT/scripts/bench_spliceai2_wg.py" \
    --fasta "$C21_FA" \
    --model-dirs "$MDIR/spliceai2_multispecies_13M_01" "$MDIR/spliceai2_multispecies_13M_02" \
    --bed "$RES/spliceai2.bed" --meta "$RES/spliceai2.meta.json" --threads 80 --threshold 0.5
eval_both "spliceai2" "$RES/spliceai2.bed"
echo "DONE 01c_hs_competitors"
PBSEOF

cat > "$ROOT/pbs/02a_at_surf.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_02a_atsurf
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=48gb
#PBS -l walltime=12:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_02a_atsurf.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export ROOT
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=64
mkdir -p "$TMPDIR" "$ROOT/results/arabidopsis" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
RES="$ROOT/results/arabidopsis"
SPL="$ROOT/data/splits"
AT_FA="$ROOT/data/arabidopsis.col-cc.fasta.gz"
AT_GFF="$ROOT/data/arabidopsis.col-cc.gff3.gz"
C5_FA="$SPL/arabidopsis_chr5.fasta"
C5_GFF="$SPL/arabidopsis_chr5.gff3"

eval_both() {
  local name="$1" bed="$2"
  "$PY_EVAL" "$ACC" -r "$C5_GFF" -q "$bed" -f "$C5_FA" --format json > "$RES/${name}.acc.json"
  "$PY_EVAL" "$IG" -r "$C5_GFF" -q "$bed" -f "$C5_FA" > "$RES/${name}.ig.acc.json"
}

"$TIME_BIN" -v -o "$RES/surf_chr5_train.time.txt" "$SURF" --train "$C5_FA" -g "$C5_GFF" -o "$RES/surf_chr5.model"
"$TIME_BIN" -v -o "$RES/surf_chr5_self.time.txt" "$SURF" "$C5_FA" --model "$RES/surf_chr5.model" -o "$RES/surf_chr5_self.bed"
eval_both "surf_chr5_self" "$RES/surf_chr5_self.bed"

"$TIME_BIN" -v -o "$RES/surf_no5_train.time.txt" "$SURF" --train "$SPL/arabidopsis_no5.fasta" -g "$SPL/arabidopsis_no5.gff3" -o "$RES/surf_no5.model"
"$TIME_BIN" -v -o "$RES/surf_no5_pred5.time.txt" "$SURF" "$C5_FA" --model "$RES/surf_no5.model" -o "$RES/surf_no5_pred5.bed"
eval_both "surf_no5_pred5" "$RES/surf_no5_pred5.bed"

"$TIME_BIN" -v -o "$RES/surf_all_train.time.txt" "$SURF" --train "$AT_FA" -g "$AT_GFF" -o "$RES/surf_all.model"
"$TIME_BIN" -v -o "$RES/surf_all_pred5.time.txt" "$SURF" "$C5_FA" --model "$RES/surf_all.model" -o "$RES/surf_all_pred5.bed"
eval_both "surf_all_pred5" "$RES/surf_all_pred5.bed"
echo "DONE 02a_at_surf"
PBSEOF

cat > "$ROOT/pbs/02b_at_competitors.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_02b_atcomp
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=64gb
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_02b_atcomp.log

set -euo pipefail
export PATH="/home/hyunsu.lim/.local/bin:$PATH"
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export ROOT
export UV_CACHE_DIR="$ROOT/.uv_cache"
export TMPDIR="$ROOT/.tmp"
mkdir -p "$TMPDIR" "$ROOT/results/arabidopsis" "$ROOT/logs"
TIME_BIN="$ROOT/time"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
PY_SM="/data1/HS/micromamba/envs/smsplice/bin/python"
RES="$ROOT/results/arabidopsis"
SPL="$ROOT/data/splits"
C5_FA="$SPL/arabidopsis_chr5.fasta"
C5_GFF="$SPL/arabidopsis_chr5.gff3"

eval_both() {
  local name="$1" bed="$2"
  "$PY_EVAL" "$ACC" -r "$C5_GFF" -q "$bed" -f "$C5_FA" --format json > "$RES/${name}.acc.json"
  "$PY_EVAL" "$IG" -r "$C5_GFF" -q "$bed" -f "$C5_FA" > "$RES/${name}.ig.acc.json"
}

"$TIME_BIN" -v -o "$RES/smsplice.time.txt" \
  "$PY_SM" "$ROOT/scripts/bench_smsplice_wg.py" \
    --organism arabidopsis --fasta "$C5_FA" --bed "$RES/smsplice.bed" --meta "$RES/smsplice.meta.json" --threads 64
eval_both "smsplice" "$RES/smsplice.bed"

"$TIME_BIN" -v -o "$RES/openspliceai.time.txt" \
  uv run --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match --with torch --with numpy python3 "$ROOT/scripts/bench_openspliceai_wg.py" \
    --fasta "$C5_FA" --model-dir "$ROOT/models/openspliceai_at_10k" \
    --bed "$RES/openspliceai.bed" --meta "$RES/openspliceai.meta.json" --threads 64 --batch 64 --threshold 0.5
eval_both "openspliceai" "$RES/openspliceai.bed"
echo "DONE 02b_at_competitors"
PBSEOF

cat > "$ROOT/pbs/03a_os_surf_12_no12.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_03a_os1
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=48gb
#PBS -l walltime=12:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_03a_os1.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export ROOT
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=64
mkdir -p "$TMPDIR" "$ROOT/results/rice" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
RES="$ROOT/results/rice"
SPL="$ROOT/data/splits"
C12_FA="$SPL/rice_chr12.fasta"
C12_GFF="$SPL/rice_chr12.gff3"

eval_both() {
  local name="$1" bed="$2"
  "$PY_EVAL" "$ACC" -r "$C12_GFF" -q "$bed" -f "$C12_FA" --format json > "$RES/${name}.acc.json"
  "$PY_EVAL" "$IG" -r "$C12_GFF" -q "$bed" -f "$C12_FA" > "$RES/${name}.ig.acc.json"
}

"$TIME_BIN" -v -o "$RES/surf_chr12_train.time.txt" "$SURF" --train "$C12_FA" -g "$C12_GFF" -o "$RES/surf_chr12.model"
"$TIME_BIN" -v -o "$RES/surf_chr12_self.time.txt" "$SURF" "$C12_FA" --model "$RES/surf_chr12.model" -o "$RES/surf_chr12_self.bed"
eval_both "surf_chr12_self" "$RES/surf_chr12_self.bed"

"$TIME_BIN" -v -o "$RES/surf_no12_train.time.txt" "$SURF" --train "$SPL/rice_no12.fasta" -g "$SPL/rice_no12.gff3" -o "$RES/surf_no12.model"
"$TIME_BIN" -v -o "$RES/surf_no12_pred12.time.txt" "$SURF" "$C12_FA" --model "$RES/surf_no12.model" -o "$RES/surf_no12_pred12.bed"
eval_both "surf_no12_pred12" "$RES/surf_no12_pred12.bed"
echo "DONE 03a_os_surf_12_no12"
PBSEOF

cat > "$ROOT/pbs/03b_os_surf_all.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_03b_osall
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=48gb
#PBS -l walltime=12:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_03b_osall.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export ROOT
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=64
mkdir -p "$TMPDIR" "$ROOT/results/rice" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
RES="$ROOT/results/rice"
SPL="$ROOT/data/splits"
OS_FA="$ROOT/data/rice.agis1.0.fasta.gz"
OS_GFF="$ROOT/data/rice.agis1.0.gff3.gz"
C12_FA="$SPL/rice_chr12.fasta"
C12_GFF="$SPL/rice_chr12.gff3"

"$TIME_BIN" -v -o "$RES/surf_all_train.time.txt" "$SURF" --train "$OS_FA" -g "$OS_GFF" -o "$RES/surf_all.model"
"$TIME_BIN" -v -o "$RES/surf_all_pred12.time.txt" "$SURF" "$C12_FA" --model "$RES/surf_all.model" -o "$RES/surf_all_pred12.bed"
"$PY_EVAL" "$ACC" -r "$C12_GFF" -q "$RES/surf_all_pred12.bed" -f "$C12_FA" --format json > "$RES/surf_all_pred12.acc.json"
"$PY_EVAL" "$IG" -r "$C12_GFF" -q "$RES/surf_all_pred12.bed" -f "$C12_FA" > "$RES/surf_all_pred12.ig.acc.json"
echo "DONE 03b_os_surf_all"
PBSEOF

cat > "$ROOT/pbs/03c_os_competitors.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_03c_oscomp
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=64gb
#PBS -l walltime=12:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_03c_oscomp.log

set -euo pipefail
export PATH="/home/hyunsu.lim/.local/bin:$PATH"
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export ROOT
export UV_CACHE_DIR="$ROOT/.uv_cache"
export TMPDIR="$ROOT/.tmp"
mkdir -p "$TMPDIR" "$ROOT/results/rice" "$ROOT/logs"
TIME_BIN="$ROOT/time"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
PY_SM="/data1/HS/micromamba/envs/smsplice/bin/python"
RES="$ROOT/results/rice"
SPL="$ROOT/data/splits"
C12_FA="$SPL/rice_chr12.fasta"
C12_GFF="$SPL/rice_chr12.gff3"

eval_both() {
  local name="$1" bed="$2"
  "$PY_EVAL" "$ACC" -r "$C12_GFF" -q "$bed" -f "$C12_FA" --format json > "$RES/${name}.acc.json"
  "$PY_EVAL" "$IG" -r "$C12_GFF" -q "$bed" -f "$C12_FA" > "$RES/${name}.ig.acc.json"
}

"$TIME_BIN" -v -o "$RES/smsplice.time.txt" \
  "$PY_SM" "$ROOT/scripts/bench_smsplice_wg.py" \
    --organism arabidopsis --fasta "$C12_FA" --bed "$RES/smsplice.bed" --meta "$RES/smsplice.meta.json" --threads 64
eval_both "smsplice" "$RES/smsplice.bed"

"$TIME_BIN" -v -o "$RES/openspliceai.time.txt" \
  uv run --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match --with torch --with numpy python3 "$ROOT/scripts/bench_openspliceai_wg.py" \
    --fasta "$C12_FA" --model-dir "$ROOT/models/openspliceai_at_10k" \
    --bed "$RES/openspliceai.bed" --meta "$RES/openspliceai.meta.json" --threads 64 --batch 64 --threshold 0.5
eval_both "openspliceai" "$RES/openspliceai.bed"
echo "DONE 03c_os_competitors"
PBSEOF

cat > "$ROOT/pbs/03d_os_surf_at_zs.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_03d_oszs
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=48gb
#PBS -l walltime=01:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_03d_oszs.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export ROOT
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=64
mkdir -p "$TMPDIR" "$ROOT/results/rice" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
RES="$ROOT/results/rice"
SPL="$ROOT/data/splits"
C12_FA="$SPL/rice_chr12.fasta"
C12_GFF="$SPL/rice_chr12.gff3"

"$TIME_BIN" -v -o "$RES/surf_at_zeroshot.time.txt" "$SURF" "$C12_FA" --model "$ROOT/results/arabidopsis/surf_all.model" -o "$RES/surf_at_zeroshot.bed"
"$PY_EVAL" "$ACC" -r "$C12_GFF" -q "$RES/surf_at_zeroshot.bed" -f "$C12_FA" --format json > "$RES/surf_at_zeroshot.acc.json"
"$PY_EVAL" "$IG" -r "$C12_GFF" -q "$RES/surf_at_zeroshot.bed" -f "$C12_FA" > "$RES/surf_at_zeroshot.ig.acc.json"
echo "DONE 03d_os_surf_at_zs"
PBSEOF

cat > "$ROOT/pbs/04_at_rep_svp.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_04_svp
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=48gb
#PBS -l walltime=06:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_04_svp.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export ROOT
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=64
mkdir -p "$TMPDIR" "$ROOT/results/svp" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
RES="$ROOT/results/svp"
AT_FA="$ROOT/data/arabidopsis.col-cc.fasta.gz"
REP_GFF="$ROOT/data/splits/arabidopsis_rep.gff3"

"$TIME_BIN" -v -o "$RES/surf_at_rep_train.time.txt" "$SURF" --train "$AT_FA" -g "$REP_GFF" -o "$RES/surf_at_rep.model"
"$TIME_BIN" -v -o "$RES/surf_at_rep_pred.time.txt" "$SURF" "$AT_FA" --model "$RES/surf_at_rep.model" --threshold 0.1 -o "$RES/surf_at_rep_pred.bed"
awk '$1=="OZ408684.1" && $6=="+" && $2>=17655000 && $2<=17659300' "$RES/surf_at_rep_pred.bed" > "$RES/svp_surf_rep.bed"
awk '$1=="OZ408687.1" && $6=="-" && $2>=3178500 && $2<=3185000' "$RES/surf_at_rep_pred.bed" > "$RES/flc_surf_rep.bed"
awk '$1=="OZ408683.1" && $6=="+" && $2>=31155900 && $2<=31160700' "$RES/surf_at_rep_pred.bed" > "$RES/flm_surf_rep.bed"
awk '$1=="OZ408684.1" && $6=="+" && $2>=27326900 && $2<=27330500' "$RES/surf_at_rep_pred.bed" > "$RES/cca1_surf_rep.bed"
echo "DONE 04_at_rep_svp"
PBSEOF

cat > "$ROOT/pbs/06a_ce_all.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_06a_ceall
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=32gb
#PBS -l walltime=04:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_06a_ceall.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export ROOT
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=64
mkdir -p "$TMPDIR" "$ROOT/results/celegans" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
RES="$ROOT/results/celegans"
CE_FA="$ROOT/data/celegans.fasta.gz"
CE_GFF="$ROOT/data/celegans.gff3.gz"
if [ ! -f "$CE_FA" ]; then
  CE_FA="$ROOT/.tmp/plot_bench/data/whole_genome/celegans.fasta.gz"
  CE_GFF="$ROOT/.tmp/plot_bench/data/whole_genome/celegans.gff3.gz"
fi

"$TIME_BIN" -v -o "$RES/surf_all_train.time.txt" "$SURF" --train "$CE_FA" -g "$CE_GFF" -o "$RES/surf_all.model"
echo "DONE 06a_ce_all"
PBSEOF

cat > "$ROOT/pbs/06b_dm_all.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_06b_dmall
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=32gb
#PBS -l walltime=04:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_06b_dmall.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export ROOT
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=64
mkdir -p "$TMPDIR" "$ROOT/results/fly" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
RES="$ROOT/results/fly"
DM_FA="$ROOT/data/fly.fasta.gz"
DM_GFF="$ROOT/data/fly.gff3.gz"
if [ ! -f "$DM_FA" ]; then
  DM_FA="$ROOT/.tmp/plot_bench/data/whole_genome/fly.fasta.gz"
  DM_GFF="$ROOT/.tmp/plot_bench/data/whole_genome/fly.gff3.gz"
fi

"$TIME_BIN" -v -o "$RES/surf_all_train.time.txt" "$SURF" --train "$DM_FA" -g "$DM_GFF" -o "$RES/surf_all.model"
echo "DONE 06b_dm_all"
PBSEOF

cat > "$ROOT/pbs/05_summarize.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_05_summary
#PBS -q workq
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=00:30:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_05_summary.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
ROOT="$ROOT" /data1/HS/micromamba/envs/edta/bin/python "$ROOT/scripts/summarize_bench.py"
PBSEOF

chmod +x "$ROOT/pbs/"*.pbs

cd "$ROOT"
JIDS=()
jid_02a=$(qsub pbs/02a_at_surf.pbs)
JIDS+=("$jid_02a")
echo "Submitted pbs/02a_at_surf.pbs -> $jid_02a"

jid_03d=$(qsub -W "depend=afterok:$jid_02a" pbs/03d_os_surf_at_zs.pbs)
JIDS+=("$jid_03d")
echo "Submitted pbs/03d_os_surf_at_zs.pbs -> $jid_03d (afterok:$jid_02a)"

for pbs in pbs/04_at_rep_svp.pbs pbs/03a_os_surf_12_no12.pbs pbs/03b_os_surf_all.pbs pbs/01a_hs_surf_21_no21.pbs pbs/01b_hs_surf_all.pbs pbs/01c_hs_competitors.pbs pbs/02b_at_competitors.pbs pbs/03c_os_competitors.pbs pbs/06a_ce_all.pbs pbs/06b_dm_all.pbs; do
  jid=$(qsub "$pbs")
  JIDS+=("$jid")
  echo "Submitted $pbs -> $jid"
done

DEPS=$(IFS=:; echo "${JIDS[*]}")
sum_jid=$(qsub -W "depend=afterok:$DEPS" pbs/05_summarize.pbs)
echo "Submitted pbs/05_summarize.pbs -> $sum_jid (afterok:$DEPS)"
