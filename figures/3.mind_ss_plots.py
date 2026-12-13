#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any, cast
from urllib.parse import unquote

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from haar import COMPLEMENT, LUT, _motif_mask, open_text
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from mind import compute_mind

plt.rcParams["svg.fonttype"] = "none"

SEED = 0
JITTER_SAMPLES = 200
EVAL_POOL = 20_000
CHUNK_BP = 1 << 24
CHUNK_PAD = 2048
GRID_COLOR = "#888888"

DATASETS: tuple[tuple[str, str, str, str], ...] = (
    (
        "arabidopsis",
        "At",
        "data/whole_genome/arabidopsis.fasta",
        "data/whole_genome/arabidopsis.gff3",
    ),
    ("rice", "Os", "data/whole_genome/rice.fasta", "data/whole_genome/rice.gff3"),
    (
        "celegans",
        "Ce",
        "data/whole_genome/celegans.fasta",
        "data/whole_genome/celegans.gff3",
    ),
    ("fly", "Dm", "data/whole_genome/fly.fasta", "data/whole_genome/fly.gff3"),
    ("human", "Hs", "data/whole_genome/human.fasta", "data/whole_genome/human.gff3"),
)

CLASS_SPECS: tuple[tuple[int, str, str, bool, str, str, float], ...] = (
    (0, "donor neg", "GT", False, "#d5206d", "o", 20.0),
    (2, "donor", "GT", True, "#de600f", "^", 28.0),
    (1, "acceptor neg", "AG", False, "#169243", "o", 20.0),
    (3, "acceptor", "AG", True, "#339cd1", "s", 22.0),
)

SITE_MOTIFS: tuple[tuple[str, str, int, tuple[int, ...]], ...] = (
    ("GT", "GT", 0, (0,)),
    ("AG", "AG", 1, (0,)),
)


def iter_fasta(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    name: str | None = None
    chunks: list[bytes] = []
    with path.open("rb") as handle:
        for line in handle:
            if line.startswith(b">"):
                if name is not None:
                    raw = b"".join(chunks)
                    yield name, LUT[np.frombuffer(raw, dtype=np.uint8)]
                    chunks.clear()
                name = line[1:].split(None, 1)[0].decode("ascii")
            else:
                stripped = line.strip()
                if stripped:
                    chunks.append(stripped)
    if name is not None:
        raw = b"".join(chunks)
        yield name, LUT[np.frombuffer(raw, dtype=np.uint8)]


def read_cds_transcripts(
    path: str | Path,
) -> dict[str, list[tuple[str, list[tuple[int, int]]]]]:
    transcripts: dict[str, tuple[str, str, list[tuple[int, int]]]] = {}
    with open_text(path) as handle:
        for line in handle:
            if line.startswith("##FASTA"):
                break
            if not line or line[0] == "#":
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 9 or fields[2] != "CDS":
                continue
            seqid = fields[0]
            a_i, b_i = int(fields[3]), int(fields[4])
            if a_i > b_i:
                continue
            strand = fields[6]
            if strand not in ("+", "-"):
                continue
            for piece in fields[8].split(";"):
                if piece.startswith("Parent="):
                    for parent in piece[7:].split(","):
                        if parent:
                            key = unquote(parent)
                            entry = transcripts.get(key)
                            if entry is None:
                                transcripts[key] = (seqid, strand, [(a_i - 1, b_i)])
                            else:
                                entry[2].append((a_i - 1, b_i))
                    break
    by_contig: dict[str, list[tuple[str, list[tuple[int, int]]]]] = defaultdict(list)
    for seqid, strand, cds_list in transcripts.values():
        if len(cds_list) >= 2:
            cds_list.sort()
            by_contig[seqid].append((strand, cds_list))
    return by_contig


def build_strand_masks(
    transcripts: list[tuple[str, list[tuple[int, int]]]],
    length: int,
    target_strand: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gt_pos = np.zeros(length, dtype=bool)
    ag_pos = np.zeros(length, dtype=bool)
    gene_mask = np.zeros(length, dtype=bool)
    for strand, spans in transcripts:
        if strand != target_strand:
            continue
        if target_strand == "+":
            tx_spans = spans
        else:
            tx_spans = sorted((length - b, length - a) for a, b in spans)
        g_lo = max(0, tx_spans[0][0])
        g_hi = min(length, tx_spans[-1][1])
        if g_hi > g_lo:
            gene_mask[g_lo:g_hi] = True
        for (_, left), (right, _) in pairwise(tx_spans):
            if left >= right:
                continue
            if 0 <= left < length:
                gt_pos[left] = True
            if 0 <= right - 1 < length:
                ag_pos[right - 1] = True
    return gt_pos, ag_pos, gene_mask


def reservoir_update(
    reservoir: np.ndarray,
    seen: int,
    values: np.ndarray,
    rng: np.random.Generator,
) -> int:
    cap = len(reservoir)
    m = len(values)
    if m == 0:
        return seen
    if seen < cap:
        take = min(cap - seen, m)
        reservoir[seen : seen + take] = values[:take]
        seen += take
        values = values[take:]
        m = len(values)
        if m == 0:
            return seen
    idx_stream = np.arange(seen + 1, seen + m + 1, dtype=np.int64)
    draws = (rng.random(m) * idx_stream).astype(np.int64)
    keep = np.flatnonzero(draws < cap)
    for k in keep:
        reservoir[int(draws[k])] = values[int(k)]
    return seen + m


def _two_sided_normal_p(z: float) -> tuple[float, float]:
    az = abs(z)
    p = math.erfc(az / math.sqrt(2.0))
    if p > 0.0:
        log10_p = math.log10(p)
    else:
        log_p = -0.5 * az * az - math.log(az) - 0.5 * math.log(math.pi / 2.0)
        log10_p = log_p / math.log(10.0)
    return p, log10_p


def _mann_whitney_u(a1: np.ndarray, a2: np.ndarray) -> tuple[float, float, float]:
    n1 = len(a1)
    n2 = len(a2)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0, 0.0
    combined = np.concatenate((a1.astype(np.float64), a2.astype(np.float64)))
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    n = n1 + n2
    ranks = np.empty(n, dtype=np.float64)
    tie_term = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        t = j - i
        if t > 1:
            tie_term += float(t * t * t - t)
        i = j
    r1 = float(np.sum(ranks[:n1]))
    u1 = r1 - 0.5 * n1 * (n1 + 1)
    mu = 0.5 * n1 * n2
    denom = float(n * (n - 1))
    sigma = math.sqrt(max(0.0, (n1 * n2 / 12.0) * ((n + 1) - tie_term / denom)))
    z = (u1 - mu) / sigma if sigma > 0.0 else 0.0
    p, _ = _two_sided_normal_p(z)
    r_rb = 2.0 * u1 / (n1 * n2) - 1.0
    return u1, p, r_rb


def quantify_species_sites(
    species: str,
    code: str,
    fasta: Path,
    gff: Path,
    seed: int = SEED,
) -> tuple[
    list[dict[str, float | int | str]],
    dict[int, np.ndarray],
    list[dict[str, float | int | str]],
]:
    t0 = time.perf_counter()
    tx_by_contig = read_cds_transcripts(gff)
    print(
        f"[{species}] parsed CDS transcripts in {time.perf_counter() - t0:.1f}s "
        f"({len(tx_by_contig)} contigs)",
        file=sys.stderr,
        flush=True,
    )

    rng = np.random.default_rng(seed)
    motif_tables = {
        name: (
            LUT[np.frombuffer(motif.encode("ascii"), dtype=np.uint8)][None, :],
            np.array([len(motif)], dtype=np.int64),
            center_offset,
            np.array(pair_off, dtype=np.int64),
        )
        for name, motif, center_offset, pair_off in SITE_MOTIFS
    }
    margin = (
        max(int(np.max(np.abs(off_arr))) for *_, off_arr in motif_tables.values()) + 1
    )

    sums = {cls_id: 0.0 for cls_id, *_ in CLASS_SPECS}
    sq_sums = {cls_id: 0.0 for cls_id, *_ in CLASS_SPECS}
    counts = {cls_id: 0 for cls_id, *_ in CLASS_SPECS}
    reservoirs = {
        cls_id: np.empty(EVAL_POOL, dtype=np.float32) for cls_id, *_ in CLASS_SPECS
    }
    seen_res = {cls_id: 0 for cls_id, *_ in CLASS_SPECS}

    for contig, seq_fwd in iter_fasta(fasta):
        txs = tx_by_contig.get(contig)
        if not txs:
            continue
        length = len(seq_fwd)
        if length <= 2 * margin:
            continue

        for target_strand in ("+", "-"):
            tx = seq_fwd if target_strand == "+" else COMPLEMENT[seq_fwd[::-1]]
            gt_pos, ag_pos, gene_mask = build_strand_masks(txs, length, target_strand)
            pos_by_name = {"GT": gt_pos, "AG": ag_pos}

            for start in range(0, length, CHUNK_BP):
                end = min(length, start + CHUNK_BP)
                seg_start = max(0, start - CHUNK_PAD)
                seg_end = min(length, end + CHUNK_PAD)
                sub_tx = tx[seg_start:seg_end]
                sub_ind = compute_mind(sub_tx)
                local_lo = start - seg_start
                local_hi = end - seg_start

                for site_name, (
                    table,
                    lengths,
                    center_offset,
                    rel_offs,
                ) in motif_tables.items():
                    centers_local = (
                        np.flatnonzero(_motif_mask(sub_tx, table, lengths))
                        + center_offset
                    )
                    centers_local = centers_local[
                        (centers_local >= max(local_lo, margin))
                        & (centers_local < min(local_hi, len(sub_tx) - margin))
                    ]
                    if len(centers_local) == 0:
                        continue
                    centers_global = centers_local + seg_start
                    is_pos = pos_by_name[site_name][centers_global]
                    is_neg = gene_mask[centers_global] & ~is_pos

                    for cls_id, _label, s_name, want_pos, *_ in CLASS_SPECS:
                        if s_name != site_name:
                            continue
                        sel_local = centers_local[is_pos if want_pos else is_neg]
                        if len(sel_local) == 0:
                            continue
                        win = sub_ind[sel_local[:, None] + rel_offs[None, :]]
                        site_means = np.nanmean(win, axis=1)
                        site_means = site_means[np.isfinite(site_means)]
                        if len(site_means) == 0:
                            continue
                        sums[cls_id] += float(np.sum(site_means, dtype=np.float64))
                        sq_sums[cls_id] += float(
                            np.sum(site_means.astype(np.float64) ** 2)
                        )
                        counts[cls_id] += len(site_means)
                        seen_res[cls_id] = reservoir_update(
                            reservoirs[cls_id],
                            seen_res[cls_id],
                            site_means.astype(np.float32),
                            rng,
                        )

            del gt_pos, ag_pos, gene_mask
            if target_strand == "-":
                del tx

    del tx_by_contig

    rows: list[dict[str, float | int | str]] = []
    sampled: dict[int, np.ndarray] = {}
    msg_parts: list[str] = []
    stats_by_cls: dict[int, tuple[int, float, float]] = {}

    for cls_id, label, site_name, _is_pos, *_ in CLASS_SPECS:
        n = counts[cls_id]
        mean = sums[cls_id] / n if n else 0.0
        var = max(0.0, sq_sums[cls_id] / n - mean * mean) if n > 1 else 0.0
        sd = float(np.sqrt(var))
        sem = sd / float(np.sqrt(n)) if n > 0 else 0.0
        stats_by_cls[cls_id] = (n, mean, sd)

        arr = reservoirs[cls_id][: min(EVAL_POOL, seen_res[cls_id])].copy()
        sampled[cls_id] = arr
        q25, med, q75 = (
            [float(v) for v in np.quantile(arr, [0.25, 0.5, 0.75])]
            if len(arr)
            else [0.0, 0.0, 0.0]
        )
        rows.append(
            {
                "species": species,
                "code": code,
                "cls_id": cls_id,
                "label": label,
                "site": site_name,
                "mean_ind": mean,
                "sd_ind": sd,
                "sem_ind": sem,
                "q25_ind": q25,
                "median_ind": med,
                "q75_ind": q75,
                "n_sites": n,
            }
        )
        msg_parts.append(f"{label}={mean:.3f}±{sd:.3f} (n={n:,})")

    stat_rows: list[dict[str, float | int | str]] = []
    for comp_name, pos_id, neg_id in (
        ("donor_vs_neg", 2, 0),
        ("acceptor_vs_neg", 3, 1),
    ):
        n1, m1, sd1 = stats_by_cls[pos_id]
        n2, m2, sd2 = stats_by_cls[neg_id]
        diff = m1 - m2
        se = math.sqrt((sd1 * sd1) / max(1, n1) + (sd2 * sd2) / max(1, n2))
        t_stat = diff / se if se > 0 else 0.0
        p_welch, log10_p_welch = _two_sided_normal_p(t_stat)
        pooled_sd = math.sqrt(
            ((n1 - 1) * sd1 * sd1 + (n2 - 1) * sd2 * sd2) / max(1, n1 + n2 - 2)
        )
        cohens_d = diff / pooled_sd if pooled_sd > 0 else 0.0

        a1 = sampled[pos_id]
        a2 = sampled[neg_id]
        u_stat, mwu_p, r_rb = _mann_whitney_u(a1, a2)
        stat_rows.append(
            {
                "species": species,
                "code": code,
                "comparison": comp_name,
                "n_pos": n1,
                "n_neg": n2,
                "mean_pos": m1,
                "mean_neg": m2,
                "diff_bp": diff,
                "cohens_d": cohens_d,
                "welch_t": t_stat,
                "welch_p": p_welch,
                "welch_log10_p": log10_p_welch,
                "mwu_n_pos": len(a1),
                "mwu_n_neg": len(a2),
                "mwu_u": u_stat,
                "mwu_p": mwu_p,
                "rank_biserial_r": r_rb,
            }
        )

    elapsed = time.perf_counter() - t0
    print(
        f"[{species}] done in {elapsed:.1f}s | " + " | ".join(msg_parts),
        file=sys.stderr,
        flush=True,
    )
    return rows, sampled, stat_rows


def save_cache(
    rows: Sequence[dict[str, float | int | str]],
    stat_rows: Sequence[dict[str, float | int | str]],
    samples_by_sp: dict[str, dict[int, np.ndarray]],
    csv_path: Path,
    stats_csv_path: Path,
    npz_path: Path,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with stats_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(stat_rows)

    arrays: dict[str, np.ndarray] = {}
    for sp, cmap in samples_by_sp.items():
        for cls_id, arr in cmap.items():
            arrays[f"{sp}_c{cls_id}"] = arr
    cast(Any, np.savez_compressed)(npz_path, **arrays)


def load_cache(
    csv_path: Path,
    npz_path: Path,
) -> tuple[list[dict[str, float | int | str]], dict[str, dict[int, np.ndarray]]]:
    rows: list[dict[str, float | int | str]] = []
    int_keys = {"cls_id", "n_sites"}
    str_keys = {"species", "code", "label", "site"}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            parsed: dict[str, float | int | str] = {}
            for k, v in raw.items():
                if k in str_keys:
                    parsed[k] = v
                elif k in int_keys:
                    parsed[k] = int(v)
                else:
                    parsed[k] = float(v)
            rows.append(parsed)

    samples_by_sp: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    with np.load(npz_path) as data:
        for key in data.files:
            sp, _, c_txt = key.rpartition("_c")
            samples_by_sp[sp][int(c_txt)] = np.asarray(data[key], dtype=np.float32)
    return rows, samples_by_sp


def plot_site_bar_jitter(
    rows: Sequence[dict[str, float | int | str]],
    samples_by_sp: dict[str, dict[int, np.ndarray]],
    site_name: str,
    output: Path,
    jitter_samples: int = JITTER_SAMPLES,
    seed: int = SEED,
) -> None:
    sp_list = [sp for sp, *_ in DATASETS if any(r["species"] == sp for r in rows)]
    code_by_sp = {sp: code for sp, code, *_ in DATASETS}
    row_lookup = {(str(r["species"]), int(r["cls_id"])): r for r in rows}
    specs = [spec for spec in CLASS_SPECS if spec[2] == site_name]

    n_sp = len(sp_list)
    fig, ax = plt.subplots(figsize=(1.55 * n_sp + 1.0, 4.4), facecolor="white", dpi=220)
    ax.set_facecolor("white")

    rng = np.random.default_rng(seed)
    x = np.arange(n_sp, dtype=np.float64)
    bar_w = 0.28
    offsets = np.array([-0.55 * bar_w, 0.55 * bar_w])

    y_cap = 6.0

    for c_idx, (cls_id, _label, _site, _is_pos, color, marker, pt_s) in enumerate(
        specs
    ):
        xpos = x + offsets[c_idx]
        means = np.array(
            [float(row_lookup[(sp, cls_id)]["mean_ind"]) for sp in sp_list],
            dtype=np.float64,
        )

        ax.bar(
            xpos,
            means,
            width=bar_w * 0.90,
            facecolor=to_rgba(color, 0.24),
            edgecolor=color,
            linewidth=1.15,
            zorder=2,
        )

        for sp_i, sp in enumerate(sp_list):
            pool = samples_by_sp.get(sp, {}).get(cls_id)
            if pool is None or len(pool) == 0:
                continue
            pool_vis = pool[pool <= y_cap]
            if len(pool_vis) == 0:
                continue
            chosen = (
                rng.choice(pool_vis, size=jitter_samples, replace=False)
                if len(pool_vis) > jitter_samples
                else pool_vis
            )
            jx = xpos[sp_i] + rng.uniform(-bar_w * 0.28, bar_w * 0.28, size=len(chosen))
            jy = chosen + rng.uniform(-0.07, 0.07, size=len(chosen))
            ax.scatter(
                jx,
                jy,
                s=pt_s * 0.58,
                marker=marker,
                facecolors=to_rgba(color, 0.22),
                edgecolors=to_rgba(color, 0.88),
                linewidths=0.72,
                zorder=3,
            )

    ax.set_ylim(0.8, y_cap + 0.25)
    yticks = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{v:.1f}" for v in yticks], fontsize=10.0, color="#000000")
    ax.tick_params(axis="y", length=3, colors="#000000")

    ax.set_xticks(x)
    ax.set_xticklabels(
        [code_by_sp[sp] for sp in sp_list],
        fontsize=11.0,
        color="#000000",
        fontstyle="italic",
    )
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_xlim(-0.52, n_sp - 0.48)
    ax.set_ylabel("mIND (bp)", fontsize=11.0, color="#000000")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#000000")
    ax.spines["left"].set_linewidth(1.1)
    ax.spines["bottom"].set_color("#000000")
    ax.spines["bottom"].set_linewidth(1.1)
    ax.grid(axis="y", color=GRID_COLOR, alpha=0.2, lw=0.6, zorder=1)
    ax.set_axisbelow(True)

    handles = [
        Line2D(
            [],
            [],
            marker=spec[5],
            linestyle="",
            markersize=8.5,
            markerfacecolor=to_rgba(spec[4], 0.24),
            markeredgecolor=to_rgba(spec[4], 0.9),
            markeredgewidth=1.2,
            label=spec[1],
        )
        for spec in specs
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(specs),
        frameon=False,
        fontsize=11.0,
        bbox_to_anchor=(0.5, 1.02),
    )

    fig.tight_layout(pad=0.9, rect=(0.0, 0.0, 1.0, 0.93))
    out_svg = output.with_suffix(".svg")
    out_png = output.with_suffix(".png")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", facecolor="white", bbox_inches="tight")
    fig.savefig(out_png, format="png", dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_svg}", file=sys.stderr)
    print(f"wrote {out_png}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jitter-samples", type=int, default=JITTER_SAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--csv", type=Path, default=Path("mind_ss_4class.csv"))
    parser.add_argument(
        "--stats-csv", type=Path, default=Path("mind_ss_4class_stats.csv")
    )
    parser.add_argument("--npz", type=Path, default=Path("mind_ss_4class_samples.npz"))
    parser.add_argument("--from-cache", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("mind_ss"))
    args = parser.parse_args()

    if args.from_cache and args.csv.exists() and args.npz.exists():
        rows, samples_by_sp = load_cache(args.csv, args.npz)
    else:
        rows = []
        stat_rows = []
        samples_by_sp = {}
        for sp, code, fa, gff in DATASETS:
            sp_rows, sp_samples, sp_stats = quantify_species_sites(
                sp, code, Path(fa), Path(gff), seed=args.seed
            )
            rows.extend(sp_rows)
            stat_rows.extend(sp_stats)
            samples_by_sp[sp] = sp_samples
        save_cache(rows, stat_rows, samples_by_sp, args.csv, args.stats_csv, args.npz)

        print(
            "\n=== Statistical Tests (Splice Site vs Intragenic Control) ===",
            file=sys.stderr,
        )
        for sr in stat_rows:
            print(
                f"  {sr['code']:<2} {sr['comparison']:<15} | "
                f"pos={sr['mean_pos']:.4f} vs neg={sr['mean_neg']:.4f} "
                f"(Δ={sr['diff_bp']:+.4f}, d={sr['cohens_d']:+.3f}) | "
                f"Welch t={sr['welch_t']:+.1f} (log10 p={sr['welch_log10_p']:.1f}) | "
                f"MWU r={sr['rank_biserial_r']:+.3f} (p={sr['mwu_p']:.2e})",
                file=sys.stderr,
            )

    for site_name, suffix in (("GT", "donor"), ("AG", "acceptor")):
        out_path = args.output.with_name(f"{args.output.stem}_{suffix}")
        plot_site_bar_jitter(
            rows,
            samples_by_sp,
            site_name,
            out_path,
            jitter_samples=args.jitter_samples,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
