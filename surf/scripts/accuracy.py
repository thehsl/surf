#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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
    path_str = str(path)
    return cast(
        IO[str],
        (gzip.open if path_str.endswith(".gz") else open)(
            path_str, mode, encoding="utf-8"
        ),
    )


def merge_spans(spans: Sequence[Span]) -> list[Span]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def parse_attributes(text: str) -> dict[str, str]:
    attributes: dict[str, str] = {}
    for item in text.split(";"):
        item = item.strip()
        if not item or "=" not in item:
            continue
        key, value = item.split("=", 1)
        key = key.strip()
        if key not in {"ID", "Parent"} and key.endswith("ID") and key[:-2].isdigit():
            key = "ID"
        attributes[key] = unquote(value.strip())
    return attributes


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
        left = (a_end + 1, a_end + 2)
        right = (b_start - 2, b_start - 1)
        if strand == "+":
            sites.append((seqid, "+", "donor", left[0], left[1]))
            sites.append((seqid, "+", "acceptor", right[0], right[1]))
        else:
            sites.append((seqid, "-", "donor", right[0], right[1]))
            sites.append((seqid, "-", "acceptor", left[0], left[1]))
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

    with open_text(path) as handle:
        for line in handle:
            if line.startswith("##FASTA"):
                break
            line = line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) == 6:
                seqid, start_s, end_s, name, score_s, strand = fields
                if strand not in ("+", "-"):
                    continue
                kind = SPLICE_FEATURE_TO_KIND.get(name)
                if kind is None:
                    continue
                try:
                    bed_start, bed_end = int(start_s), int(end_s)
                except ValueError:
                    continue
                if bed_start < 0 or bed_start >= bed_end:
                    continue
                key = (seqid, strand, kind, bed_start + 1, bed_end)
                score = parse_score(score_s)
                prev = sites.get(key)
                if key not in sites or (
                    score is not None and (prev is None or score > prev)
                ):
                    sites[key] = score
                continue
            if len(fields) != 9:
                continue
            seqid, _, feature, start_s, end_s, score_s, strand, _, attrs_text = fields
            if strand not in ("+", "-"):
                continue
            try:
                start, end = int(start_s), int(end_s)
            except ValueError:
                continue
            if start < 1 or start > end:
                continue
            kind = SPLICE_FEATURE_TO_KIND.get(feature)
            if kind is not None:
                key: SiteKey = (seqid, strand, kind, start, end)
                score = parse_score(score_s)
                prev = sites.get(key)
                if key not in sites or (
                    score is not None and (prev is None or score > prev)
                ):
                    sites[key] = score
                continue
            if feature not in ("CDS", "exon"):
                continue
            parent_raw = parse_attributes(attrs_text).get("Parent", "")
            for parent in (p.strip() for p in parent_raw.split(",") if p.strip()):
                tx_meta.setdefault(parent, (seqid, strand))
                if feature == "CDS":
                    tx_cds.setdefault(parent, []).append((start, end))
                else:
                    tx_exon.setdefault(parent, []).append((start, end))

    for parent, (seqid, strand) in tx_meta.items():
        spans = tx_cds.get(parent)
        if not spans and not protein_coding_only:
            spans = tx_exon.get(parent)
        if not spans:
            continue
        for key in extract_intron_sites(seqid, strand, spans):
            sites.setdefault(key, None)

    donors = sum(1 for k in sites if k[2] == "donor")
    acceptors = sum(1 for k in sites if k[2] == "acceptor")
    meta = {
        "donors": donors,
        "acceptors": acceptors,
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
        name = None
        chunks = []

    with open_text(path) as handle:
        for line_no, line in enumerate(handle, 1):
            stripped = line.strip()
            if stripped.startswith(">"):
                if name is not None:
                    flush()
                parts = stripped[1:].split()
                if not parts or parts[0] in seqs:
                    raise ValueError(f"{path}:{line_no}: missing or duplicate FASTA ID")
                name = parts[0]
            elif stripped:
                if name is None:
                    raise ValueError(f"{path}:{line_no}: expected a FASTA header")
                chunks.append("".join(stripped.split()))
    if name is None:
        raise ValueError(f"{path}: no FASTA records")
    flush()
    return seqs


def is_canonical_site(seqs: dict[str, str], site: SiteKey) -> bool | None:
    seqid, strand, kind, start, end = site
    seq = seqs.get(seqid)
    if seq is None or start < 1 or end > len(seq) or end - start != 1:
        return None
    expected = CANONICAL_DINUCS.get((strand, kind))
    if expected is None:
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
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "reference": self.reference,
            "prediction": self.prediction,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "pr_auc": self.pr_auc,
        }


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
    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0
    idx = 0
    total = len(scored)
    while idx < total:
        curr_score = scored[idx][0]
        while idx < total and scored[idx][0] == curr_score:
            if scored[idx][1]:
                tp += 1
            else:
                fp += 1
            idx += 1
        recall = tp / n_ref
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return ap


def score_sites(ref: set[SiteKey], pred: dict[SiteKey, float | None]) -> SiteMetrics:
    n_ref = len(ref)
    n_pred = len(pred)
    tp = sum(1 for key in pred if key in ref)
    fp = n_pred - tp
    fn = n_ref - tp
    if n_ref == 0 and n_pred == 0:
        return SiteMetrics(tp, fp, fn, n_ref, n_pred, None, None, None, None)
    precision = tp / n_pred if n_pred > 0 else 0.0
    recall = tp / n_ref if n_ref > 0 else 0.0
    denom = precision + recall
    f1 = 2.0 * precision * recall / denom if denom > 0.0 else 0.0
    pr_auc = compute_pr_auc(ref, pred)
    return SiteMetrics(tp, fp, fn, n_ref, n_pred, precision, recall, f1, pr_auc)


def evaluate(
    ref: set[SiteKey],
    pred: dict[SiteKey, float | None],
    seqs: dict[str, str] | None = None,
) -> dict[str, SiteMetrics]:
    ref_donor = {k for k in ref if k[2] == "donor"}
    ref_acc = {k for k in ref if k[2] == "acceptor"}
    pred_donor = {k: v for k, v in pred.items() if k[2] == "donor"}
    pred_acc = {k: v for k, v in pred.items() if k[2] == "acceptor"}
    result: dict[str, SiteMetrics] = {
        "donor": score_sites(ref_donor, pred_donor),
        "acceptor": score_sites(ref_acc, pred_acc),
        "overall": score_sites(ref, pred),
    }
    if seqs is not None:
        for kind, r_sub, p_sub in (
            ("donor", ref_donor, pred_donor),
            ("acceptor", ref_acc, pred_acc),
        ):
            for label, flag in (("canonical", True), ("non-canonical", False)):
                r_filt = {k for k in r_sub if is_canonical_site(seqs, k) is flag}
                p_filt = {
                    k: v for k, v in p_sub.items() if is_canonical_site(seqs, k) is flag
                }
                result[f"{kind}-{label}"] = score_sites(r_filt, p_filt)
    return result


def format_value(value: float | None, pct: bool) -> str:
    if value is None:
        return "NA"
    return f"{value:.2%}" if pct else str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--reference", required=True)
    parser.add_argument("-q", "--query", required=True)
    parser.add_argument("-f", "--fasta")
    parser.add_argument("--protein-coding-only", action="store_true")
    parser.add_argument("--format", choices=("text", "tsv", "json"), default="text")
    args = parser.parse_args(argv)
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
        parser.error(str(exc))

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
            print(
                "\t".join(
                    (
                        name,
                        *(
                            "NA"
                            if d[k] is None
                            else f"{d[k]:.8f}"
                            if k in keys[:4]
                            else str(d[k])
                            for k in keys
                        ),
                    )
                )
            )
    else:
        rows: list[tuple[str, ...]] = [
            ("metric", "F1", "precision", "recall", "PR-AUC", "TP", "FP", "FN")
        ]
        for name in order:
            d = result[name].as_dict()
            rows.append(
                (
                    name,
                    *(
                        format_value(d[k], k in ("f1", "precision", "recall", "pr_auc"))
                        for k in (
                            "f1",
                            "precision",
                            "recall",
                            "pr_auc",
                            "tp",
                            "fp",
                            "fn",
                        )
                    ),
                )
            )
        widths = [max(map(len, col)) for col in zip(*rows, strict=True)]
        for row in rows:
            print(
                "  ".join(
                    value.ljust(width) for value, width in zip(row, widths, strict=True)
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
