#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import IO, cast
from urllib.parse import unquote

Span = tuple[int, int]
SiteKey = tuple[str, str, str, int, int]

SPLICE_FEATURE_TO_KIND: dict[str, str] = {
    "five_prime_cis_splice_site": "donor",
    "three_prime_cis_splice_site": "acceptor",
    "donor": "donor",
    "acceptor": "acceptor",
}
CANONICAL_DINUCS: dict[tuple[str, str], str] = {
    ("+", "donor"): "GT",
    ("+", "acceptor"): "AG",
    ("-", "donor"): "AC",
    ("-", "acceptor"): "CT",
}
BASE_ORDER: tuple[str, ...] = ("donor", "acceptor", "overall")
CANONICAL_ORDER: tuple[str, ...] = (
    "donor-canonical",
    "donor-non-canonical",
    "acceptor-canonical",
    "acceptor-non-canonical",
)


def open_text(path: str | Path, mode: str = "rt") -> IO[str]:
    p = str(path)
    return cast(
        IO[str], (gzip.open if p.endswith(".gz") else open)(p, mode, encoding="utf-8")
    )


def merge_spans(spans: Sequence[Span]) -> list[Span]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for s, e in ordered[1:]:
        if s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def parse_attributes(text: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for item in text.split(";"):
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        k = k.strip()
        if k not in {"ID", "Parent"} and k.endswith("ID") and k[:-2].isdigit():
            k = "ID"
        attrs[k] = unquote(v.strip())
    return attrs


def extract_intron_sites(
    seqid: str, strand: str, spans: Sequence[Span]
) -> list[SiteKey]:
    merged = merge_spans(spans)
    if len(merged) < 2 or strand not in ("+", "-"):
        return []
    sites: list[SiteKey] = []
    for (_, a_end), (b_start, _) in pairwise(merged):
        if b_start < a_end + 3:
            continue
        left, right = (a_end + 1, a_end + 2), (b_start - 2, b_start - 1)
        d, a = (left, right) if strand == "+" else (right, left)
        sites.append((seqid, strand, "donor", d[0], d[1]))
        sites.append((seqid, strand, "acceptor", a[0], a[1]))
    return sites


def parse_score(raw: str) -> float | None:
    raw = raw.strip()
    if not raw or raw == ".":
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def parse_splice_sites(
    path: str | Path, *, protein_coding_only: bool = False
) -> tuple[dict[SiteKey, float | None], dict[str, int]]:
    sites: dict[SiteKey, float | None] = {}
    tx_meta: dict[str, tuple[str, str]] = {}
    tx_cds: dict[str, list[Span]] = {}
    tx_exon: dict[str, list[Span]] = {}

    def record(key: SiteKey, score: float | None) -> None:
        prev = sites.get(key)
        if key not in sites or (score is not None and (prev is None or score > prev)):
            sites[key] = score

    with open_text(path) as handle:
        for line in handle:
            if line.startswith("##FASTA"):
                break
            t = line.rstrip("\r\n")
            if not t or t.startswith("#"):
                continue
            f = t.split("\t")
            if len(f) == 6:
                seqid, s_s, e_s, name, sc_s, strand = f
                kind = SPLICE_FEATURE_TO_KIND.get(name)
                if strand not in ("+", "-") or kind is None:
                    continue
                try:
                    bs, be = int(s_s), int(e_s)
                except ValueError:
                    continue
                if 0 <= bs < be:
                    record((seqid, strand, kind, bs + 1, be), parse_score(sc_s))
                continue
            if len(f) != 9 or f[6] not in ("+", "-"):
                continue
            seqid, _, feat, s_s, e_s, sc_s, strand, _, attrs = f
            try:
                s, e = int(s_s), int(e_s)
            except ValueError:
                continue
            if s < 1 or s > e:
                continue
            kind = SPLICE_FEATURE_TO_KIND.get(feat)
            if kind is not None:
                record((seqid, strand, kind, s, e), parse_score(sc_s))
            elif feat in ("CDS", "exon"):
                target = tx_cds if feat == "CDS" else tx_exon
                for p in parse_attributes(attrs).get("Parent", "").split(","):
                    p = p.strip()
                    if p:
                        tx_meta.setdefault(p, (seqid, strand))
                        target.setdefault(p, []).append((s, e))

    for parent, (seqid, strand) in tx_meta.items():
        spans = tx_cds.get(parent) or (
            None if protein_coding_only else tx_exon.get(parent)
        )
        if spans:
            for key in extract_intron_sites(seqid, strand, spans):
                sites.setdefault(key, None)

    donors = sum(1 for k in sites if k[2] == "donor")
    meta = {
        "donors": donors,
        "acceptors": len(sites) - donors,
        "total_sites": len(sites),
        "unique_seqids": len({k[0] for k in sites}),
    }
    return sites, meta


def read_fasta_seqs(path: str | Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    name: str | None = None
    chunks: list[str] = []

    def flush() -> None:
        nonlocal name, chunks
        assert name is not None
        if not chunks:
            raise ValueError(f"{path}: empty FASTA record '{name}'")
        seqs[name] = "".join(chunks).upper()
        name, chunks = None, []

    with open_text(path) as handle:
        for lineno, line in enumerate(handle, 1):
            t = line.strip()
            if t.startswith(">"):
                if name is not None:
                    flush()
                parts = t[1:].split()
                if not parts or parts[0] in seqs:
                    raise ValueError(f"{path}:{lineno}: missing or duplicate FASTA ID")
                name = parts[0]
            elif t:
                if name is None:
                    raise ValueError(f"{path}:{lineno}: expected a FASTA header")
                chunks.append("".join(t.split()))
    if name is None:
        raise ValueError(f"{path}: no FASTA records")
    flush()
    return seqs


def is_canonical_site(seqs: dict[str, str], site: SiteKey) -> bool | None:
    seqid, strand, kind, start, end = site
    seq = seqs.get(seqid)
    expected = CANONICAL_DINUCS.get((strand, kind))
    if (
        seq is None
        or expected is None
        or start < 1
        or end > len(seq)
        or end - start != 1
    ):
        return None
    return seq[start - 1 : end] == expected


@dataclass(frozen=True, slots=True)
class SiteMetrics:
    tp: int
    fp: int
    fn: int
    reference: int
    prediction: int
    precision: float | None
    recall: float | None
    f1: float | None
    pr_auc: float | None

    def as_dict(self) -> dict[str, int | float | None]:
        return asdict(self)


def compute_pr_auc(
    ref: set[SiteKey], pred: dict[SiteKey, float | None]
) -> float | None:
    n_ref = len(ref)
    if n_ref == 0:
        return None
    if not pred:
        return 0.0
    scored: list[tuple[float, bool]] = []
    for key, score in pred.items():
        if score is None or not math.isfinite(score):
            return None
        scored.append((score, key in ref))
    scored.sort(key=lambda item: item[0], reverse=True)
    tp = fp = idx = 0
    prev_rec = ap = 0.0
    while idx < len(scored):
        s = scored[idx][0]
        while idx < len(scored) and scored[idx][0] == s:
            if scored[idx][1]:
                tp += 1
            else:
                fp += 1
            idx += 1
        rec = tp / n_ref
        ap += (rec - prev_rec) * (tp / (tp + fp))
        prev_rec = rec
    return ap


def score_sites(ref: set[SiteKey], pred: dict[SiteKey, float | None]) -> SiteMetrics:
    n_ref, n_pred = len(ref), len(pred)
    tp = sum(1 for k in pred if k in ref)
    fp, fn = n_pred - tp, n_ref - tp
    if n_ref == 0 and n_pred == 0:
        return SiteMetrics(tp, fp, fn, n_ref, n_pred, None, None, None, None)
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_ref if n_ref else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if prec + rec > 0.0 else 0.0
    return SiteMetrics(
        tp, fp, fn, n_ref, n_pred, prec, rec, f1, compute_pr_auc(ref, pred)
    )


def evaluate(
    ref: set[SiteKey],
    pred: dict[SiteKey, float | None],
    seqs: dict[str, str] | None = None,
) -> dict[str, SiteMetrics]:
    r_d, r_a = (
        {k for k in ref if k[2] == "donor"},
        {k for k in ref if k[2] == "acceptor"},
    )
    p_d = {k: v for k, v in pred.items() if k[2] == "donor"}
    p_a = {k: v for k, v in pred.items() if k[2] == "acceptor"}
    result = {
        "donor": score_sites(r_d, p_d),
        "acceptor": score_sites(r_a, p_a),
        "overall": score_sites(ref, pred),
    }
    if seqs is not None:
        for kind, rs, ps in (("donor", r_d, p_d), ("acceptor", r_a, p_a)):
            for label, flag in (("canonical", True), ("non-canonical", False)):
                result[f"{kind}-{label}"] = score_sites(
                    {k for k in rs if is_canonical_site(seqs, k) is flag},
                    {k: v for k, v in ps.items() if is_canonical_site(seqs, k) is flag},
                )
    return result


def format_value(value: float | None, pct: bool) -> str:
    return "NA" if value is None else (f"{value:.2%}" if pct else str(value))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("-r", "--reference", required=True)
    p.add_argument("-q", "--query", required=True)
    p.add_argument("-f", "--fasta")
    p.add_argument("--protein-coding-only", action="store_true")
    p.add_argument("--format", choices=("text", "tsv", "json"), default="text")
    args = p.parse_args(argv)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_ref = pool.submit(
                parse_splice_sites,
                args.reference,
                protein_coding_only=args.protein_coding_only,
            )
            f_pred = pool.submit(
                parse_splice_sites,
                args.query,
                protein_coding_only=args.protein_coding_only,
            )
            f_seqs = pool.submit(read_fasta_seqs, args.fasta) if args.fasta else None
            ref_dict, ref_meta = f_ref.result()
            pred_dict, pred_meta = f_pred.result()
            seqs = f_seqs.result() if f_seqs is not None else None
        result = evaluate(set(ref_dict), pred_dict, seqs=seqs)
    except (ValueError, OSError) as exc:
        p.error(str(exc))

    order = BASE_ORDER + (CANONICAL_ORDER if seqs is not None else ())
    if args.format == "json":
        print(
            json.dumps(
                {
                    "settings": {
                        "protein_coding_only": args.protein_coding_only,
                        "canonical_breakdown": seqs is not None,
                    },
                    "reference": ref_meta,
                    "query": pred_meta,
                    "metrics": {k: result[k].as_dict() for k in order},
                },
                indent=2,
            )
        )
    elif args.format == "tsv":
        keys = (
            "f1",
            "precision",
            "recall",
            "pr_auc",
            "tp",
            "fp",
            "fn",
            "reference",
            "prediction",
        )
        print("\t".join(("metric", *keys)))
        for name in order:
            d = result[name].as_dict()
            vals = (
                "NA"
                if d[k] is None
                else (f"{d[k]:.8f}" if k in keys[:4] else str(d[k]))
                for k in keys
            )
            print("\t".join((name, *vals)))
    else:
        cols = ("f1", "precision", "recall", "pr_auc", "tp", "fp", "fn")
        rows = [("metric", "F1", "precision", "recall", "PR-AUC", "TP", "FP", "FN")]
        for name in order:
            d = result[name].as_dict()
            rows.append((name, *(format_value(d[k], k in cols[:4]) for k in cols)))
        widths = [max(map(len, col)) for col in zip(*rows, strict=True)]
        for row in rows:
            print("  ".join(v.ljust(w) for v, w in zip(row, widths, strict=True)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
