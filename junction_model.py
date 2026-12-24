#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.covariance import OAS
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

FIGURES_DIR = Path(__file__).resolve().parent / "figures"
if str(FIGURES_DIR) not in sys.path:
    sys.path.insert(0, str(FIGURES_DIR))

haar: Any = importlib.import_module("haar")

RUST_DEFAULT_SIZES: tuple[int, ...] = (2, 3, 4, 8, 16, 32, 64, 128)
MIN_INTRON_LEN = 4
STUDY_FOLDS = 5


def disjoint_min_len(sizes: Sequence[int]) -> int:
    return max(sizes) + 4


@dataclass(frozen=True)
class LinearBasis:
    mean: NDArray[np.float64]
    proj: NDArray[np.float64]

    def transform(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (x - self.mean) @ self.proj

    @property
    def dim(self) -> int:
        return int(self.proj.shape[1])


def fit_basis(x: NDArray[np.float64]) -> LinearBasis:
    mean = x.mean(axis=0)
    xc = x - mean
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    tol = max(xc.shape) * np.finfo(float).eps * float(s[0])
    rank = int(np.sum(s > tol))
    inv_s = np.sqrt(max(len(xc) - 1, 1)) / s[:rank]
    proj = vt[:rank].T * inv_s
    return LinearBasis(mean=mean, proj=proj)


@dataclass(frozen=True)
class Locus:
    contig: str
    strand: int
    start: int
    end: int
    true_donors: NDArray[np.int64]
    true_acceptors: NDArray[np.int64]
    true_introns: frozenset[tuple[int, int]]


@dataclass(frozen=True)
class PairDataset:
    z_d: NDArray[np.float64]
    z_a: NDArray[np.float64]
    di: NDArray[np.int64]
    ai: NDArray[np.int64]
    lengths: NDArray[np.int64]
    labels: NDArray[np.int8]
    folds: NDArray[np.int64]
    loci: list[Locus]
    locus_of_pair: NDArray[np.int64]
    sizes: tuple[int, ...]
    mapping: str | None
    genome: dict[str, NDArray[np.uint8]]


@dataclass(frozen=True)
class GaussianParams:
    basis: LinearBasis
    mu_pos: NDArray[np.float64]
    mu_neg: NDArray[np.float64]
    prec_pos: NDArray[np.float64]
    prec_neg: NDArray[np.float64]
    logdet_pos: float
    logdet_neg: float
    log_prior_odds: float

    def llr(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        xw = self.basis.transform(x)
        dp = xw - self.mu_pos
        dn = xw - self.mu_neg
        qp = np.einsum("ij,jk,ik->i", dp, self.prec_pos, dp)
        qn = np.einsum("ij,jk,ik->i", dn, self.prec_neg, dn)
        return 0.5 * ((qn - qp) + (self.logdet_neg - self.logdet_pos))

    def logit(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.llr(x) + self.log_prior_odds


@dataclass(frozen=True)
class PairGaussianModel:
    joint: GaussianParams
    donor: GaussianParams
    acceptor: GaussianParams
    log_prior_odds: float

    def score_joint_llr(
        self,
        z_d: NDArray[np.float64],
        z_a: NDArray[np.float64],
        di: NDArray[np.int64],
        ai: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        return self.joint.llr(np.hstack((z_d[di], z_a[ai])))

    def score_additive_llr(
        self,
        z_d: NDArray[np.float64],
        z_a: NDArray[np.float64],
        di: NDArray[np.int64],
        ai: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        return self.donor.llr(z_d[di]) + self.acceptor.llr(z_a[ai])

    def score_joint_logit(
        self,
        z_d: NDArray[np.float64],
        z_a: NDArray[np.float64],
        di: NDArray[np.int64],
        ai: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        return self.score_joint_llr(z_d, z_a, di, ai) + self.log_prior_odds

    def score_additive_logit(
        self,
        z_d: NDArray[np.float64],
        z_a: NDArray[np.float64],
        di: NDArray[np.int64],
        ai: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        return self.score_additive_llr(z_d, z_a, di, ai) + self.log_prior_odds


@dataclass(frozen=True)
class SiteLogRegModel:
    basis: LinearBasis
    w: NDArray[np.float64]
    b: float

    def logit(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.basis.transform(x) @ self.w + self.b


@dataclass(frozen=True)
class AdditivePairModel:
    basis_d: LinearBasis
    basis_a: LinearBasis
    w_d: NDArray[np.float64]
    w_a: NDArray[np.float64]
    b: float

    def logit(
        self,
        z_d: NDArray[np.float64],
        z_a: NDArray[np.float64],
        di: NDArray[np.int64],
        ai: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        sd = self.basis_d.transform(z_d) @ self.w_d
        sa = self.basis_a.transform(z_a) @ self.w_a
        return sd[di] + sa[ai] + self.b


@dataclass(frozen=True)
class BilinearPairModel:
    basis_d: LinearBasis
    basis_a: LinearBasis
    w_d: NDArray[np.float64]
    w_a: NDArray[np.float64]
    w_bi: NDArray[np.float64]
    b: float

    def logit(
        self,
        z_d: NDArray[np.float64],
        z_a: NDArray[np.float64],
        di: NDArray[np.int64],
        ai: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        xd = self.basis_d.transform(z_d)
        xa = self.basis_a.transform(z_a)
        sd = xd @ self.w_d
        sa = xa @ self.w_a
        u = xd @ self.w_bi
        cross = np.einsum("ij,ij->i", u[di], xa[ai])
        return sd[di] + sa[ai] + cross + self.b


def build_pair_dataset(
    fasta: Path,
    gff: Path,
    sizes: Sequence[int] = RUST_DEFAULT_SIZES,
    mapping: str | None = None,
) -> PairDataset:
    genome = haar._read_fasta(fasta)
    by_contig = haar._parse_cds_transcripts(gff)
    dim = len(sizes) * (2 if mapping is not None else 6)

    loci: list[Locus] = []
    zd_parts: list[NDArray[np.float64]] = []
    za_parts: list[NDArray[np.float64]] = []
    di_parts: list[NDArray[np.int64]] = []
    ai_parts: list[NDArray[np.int64]] = []
    len_parts: list[NDArray[np.int64]] = []
    y_parts: list[NDArray[np.int8]] = []
    locus_parts: list[NDArray[np.int64]] = []
    fold_parts: list[int] = []

    d_offset = 0
    a_offset = 0
    locus_counter = 0

    for contig in sorted(by_contig):
        fwd = genome[contig]
        seq_len = len(fwd)
        rev: NDArray[np.uint8] | None = None
        by_strand: dict[int, list[list[tuple[int, int]]]] = {0: [], 1: []}
        for strand, cds in by_contig[contig]:
            by_strand[strand].append(cds)
        for s_idx in (0, 1):
            strand_txs = by_strand[s_idx]
            if not strand_txs:
                continue
            if s_idx == 0:
                seq = fwd
            else:
                if rev is None:
                    rev = haar._revcomp(fwd)
                seq = rev
            tx_items: list[tuple[int, int, list[tuple[int, int]]]] = []
            true_all: set[tuple[int, int]] = set()
            for cds in strand_txs:
                lo = cds[0][0]
                hi = min(cds[-1][1], seq_len)
                if s_idx == 0:
                    olo, ohi = lo, hi
                else:
                    olo, ohi = max(0, seq_len - hi), max(0, seq_len - lo)
                ivs: list[tuple[int, int]] = []
                for a, b in pairwise(cds):
                    e0, s1 = a[1], b[0]
                    if s1 - e0 < MIN_INTRON_LEN or s1 > seq_len:
                        continue
                    d = e0 if s_idx == 0 else seq_len - s1
                    ac = s1 if s_idx == 0 else seq_len - e0
                    if (
                        0 <= d
                        and ac <= seq_len
                        and ac - d >= MIN_INTRON_LEN
                        and seq[d] == 2
                        and seq[d + 1] == 3
                        and seq[ac - 2] == 0
                        and seq[ac - 1] == 2
                    ):
                        ivs.append((d, ac))
                        true_all.add((d, ac))
                if ivs:
                    tx_items.append((olo, ohi, ivs))
            if not tx_items:
                continue
            tx_items.sort(key=lambda x: (x[0], x[1]))
            merged: list[tuple[int, int, set[int], set[int], set[tuple[int, int]]]] = []
            for olo, ohi, ivs in tx_items:
                if not merged or olo > merged[-1][1]:
                    merged.append(
                        (
                            olo,
                            ohi,
                            {d for d, _ in ivs},
                            {ac for _, ac in ivs},
                            set(ivs),
                        )
                    )
                else:
                    prev = merged[-1]
                    prev[2].update(d for d, _ in ivs)
                    prev[3].update(ac for _, ac in ivs)
                    prev[4].update(ivs)
                    merged[-1] = (prev[0], max(prev[1], ohi), prev[2], prev[3], prev[4])

            all_d_coords: list[int] = []
            all_a_coords: list[int] = []
            for olo, ohi, ds_set, acs_set, iv_set in merged:
                ds = np.array(sorted(ds_set), dtype=np.int64)
                acs = np.array(sorted(acs_set), dtype=np.int64)
                l_idx = len(loci)
                loci.append(
                    Locus(
                        contig=contig,
                        strand=s_idx,
                        start=olo,
                        end=ohi,
                        true_donors=ds,
                        true_acceptors=acs,
                        true_introns=frozenset(iv_set),
                    )
                )
                d_base = d_offset + len(all_d_coords)
                a_base = a_offset + len(all_a_coords)
                all_d_coords.extend(int(x) for x in ds)
                all_a_coords.extend(int(x) for x in acs)
                local_di: list[int] = []
                local_ai: list[int] = []
                local_len: list[int] = []
                local_y: list[int] = []
                for i, d_pos in enumerate(ds):
                    d_val = int(d_pos)
                    j0 = int(np.searchsorted(acs, d_val + MIN_INTRON_LEN, side="left"))
                    if j0 >= len(acs):
                        continue
                    for j in range(j0, len(acs)):
                        a_val = int(acs[j])
                        local_di.append(d_base + i)
                        local_ai.append(a_base + j)
                        local_len.append(a_val - d_val)
                        local_y.append(1 if (d_val, a_val) in true_all else 0)
                if local_di:
                    di_parts.append(np.array(local_di, dtype=np.int64))
                    ai_parts.append(np.array(local_ai, dtype=np.int64))
                    len_parts.append(np.array(local_len, dtype=np.int64))
                    y_parts.append(np.array(local_y, dtype=np.int8))
                    locus_parts.append(np.full(len(local_di), l_idx, dtype=np.int64))
                fold_parts.append(locus_counter % STUDY_FOLDS)
                locus_counter += 1

            zd = haar.eval_wavelet_features(
                seq,
                np.array(all_d_coords, dtype=np.int64),
                sizes=sizes,
                mapping=mapping,
                excise=True,
            ).astype(np.float64)
            za = haar.eval_wavelet_features(
                seq,
                np.array(all_a_coords, dtype=np.int64) - 2,
                sizes=sizes,
                mapping=mapping,
                excise=True,
            ).astype(np.float64)
            zd_parts.append(zd)
            za_parts.append(za)
            d_offset += len(all_d_coords)
            a_offset += len(all_a_coords)
        locus_counter += 1

    if not di_parts:
        empty_f = np.empty((0, dim), dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        return PairDataset(
            z_d=empty_f,
            z_a=empty_f,
            di=empty_i,
            ai=empty_i,
            lengths=empty_i,
            labels=np.empty(0, dtype=np.int8),
            folds=empty_i,
            loci=loci,
            locus_of_pair=empty_i,
            sizes=tuple(sizes),
            mapping=mapping,
            genome=genome,
        )

    return PairDataset(
        z_d=np.vstack(zd_parts),
        z_a=np.vstack(za_parts),
        di=np.concatenate(di_parts),
        ai=np.concatenate(ai_parts),
        lengths=np.concatenate(len_parts),
        labels=np.concatenate(y_parts),
        folds=np.array(fold_parts, dtype=np.int64),
        loci=loci,
        locus_of_pair=np.concatenate(locus_parts),
        sizes=tuple(sizes),
        mapping=mapping,
        genome=genome,
    )


def _fit_oas_gaussian(
    x: NDArray[np.float64], y: NDArray[np.int8]
) -> tuple[GaussianParams, float]:
    basis = fit_basis(x)
    xw = basis.transform(x)
    xp = xw[y == 1]
    xn = xw[y == 0]
    op = OAS().fit(xp)
    on = OAS().fit(xn)
    _, logdet_p = np.linalg.slogdet(op.covariance_)
    _, logdet_n = np.linalg.slogdet(on.covariance_)
    prior_odds = float(np.log(len(xp) / len(xn)))
    return (
        GaussianParams(
            basis=basis,
            mu_pos=op.location_,
            mu_neg=on.location_,
            prec_pos=op.precision_,
            prec_neg=on.precision_,
            logdet_pos=float(logdet_p),
            logdet_neg=float(logdet_n),
            log_prior_odds=prior_odds,
        ),
        (float(op.shrinkage_), float(on.shrinkage_)),
    )


def fit_pair_oas_qda(
    z_d: NDArray[np.float64],
    z_a: NDArray[np.float64],
    di: NDArray[np.int64],
    ai: NDArray[np.int64],
    y: NDArray[np.int8],
) -> tuple[PairGaussianModel, tuple[float, float]]:
    xd = z_d[di]
    xa = z_a[ai]
    joint, sh_j = _fit_oas_gaussian(np.hstack((xd, xa)), y)
    donor, _ = _fit_oas_gaussian(xd, y)
    acceptor, _ = _fit_oas_gaussian(xa, y)
    return (
        PairGaussianModel(
            joint=joint,
            donor=donor,
            acceptor=acceptor,
            log_prior_odds=joint.log_prior_odds,
        ),
        sh_j,
    )


def _compact_indices(
    z_d: NDArray[np.float64],
    z_a: NDArray[np.float64],
    di: NDArray[np.int64],
    ai: NDArray[np.int64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    ud, inv_d = np.unique(di, return_inverse=True)
    ua, inv_a = np.unique(ai, return_inverse=True)
    return z_d[ud], z_a[ua], inv_d, inv_a


def _newton_logistic(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    tol: float = 1e-8,
    max_iter: int = 50,
) -> tuple[NDArray[np.float64], float]:
    n, d = x.shape
    theta = np.zeros(d + 1, dtype=np.float64)
    p0 = float(np.clip(y.mean(), 1e-12, 1.0 - 1e-12))
    theta[-1] = float(np.log(p0 / (1.0 - p0)))
    x_aug = np.empty((n, d + 1), dtype=np.float64)
    x_aug[:, :d] = x
    x_aug[:, d] = 1.0
    inv_n = 1.0 / n
    for _ in range(max_iter):
        logits = x_aug @ theta
        probs = expit(logits)
        grad = (x_aug.T @ (probs - y)) * inv_n
        if float(np.max(np.abs(grad))) < tol:
            break
        w = probs * (1.0 - probs)
        h = (x_aug.T * w) @ x_aug * inv_n
        step = np.linalg.solve(h, grad)
        cur_loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
        g_dot = float(grad @ step)
        if g_dot <= 0.0:
            break
        alpha = 1.0
        while alpha > 1e-12:
            cand = theta - alpha * step
            c_logits = x_aug @ cand
            c_loss = float(np.mean(np.logaddexp(0.0, c_logits) - y * c_logits))
            if c_loss <= cur_loss - 1e-4 * alpha * g_dot:
                theta = cand
                break
            alpha *= 0.5
        else:
            break
    return theta[:d], float(theta[d])


def fit_site_logreg(x: NDArray[np.float64], y: NDArray[np.int8]) -> SiteLogRegModel:
    basis = fit_basis(x)
    xw = basis.transform(x)
    w, b = _newton_logistic(xw, y.astype(np.float64))
    return SiteLogRegModel(basis=basis, w=w, b=b)


def fit_additive_logreg(
    z_d: NDArray[np.float64],
    z_a: NDArray[np.float64],
    di: NDArray[np.int64],
    ai: NDArray[np.int64],
    y: NDArray[np.int8],
) -> AdditivePairModel:
    basis_d = fit_basis(z_d[di])
    basis_a = fit_basis(z_a[ai])
    xd = basis_d.transform(z_d[di])
    xa = basis_a.transform(z_a[ai])
    w, b = _newton_logistic(np.hstack((xd, xa)), y.astype(np.float64))
    return AdditivePairModel(
        basis_d=basis_d,
        basis_a=basis_a,
        w_d=w[: basis_d.dim],
        w_a=w[basis_d.dim :],
        b=b,
    )


def fit_bilinear_logreg(
    z_d: NDArray[np.float64],
    z_a: NDArray[np.float64],
    di: NDArray[np.int64],
    ai: NDArray[np.int64],
    y: NDArray[np.int8],
) -> tuple[BilinearPairModel, float]:
    basis_d = fit_basis(z_d[di])
    basis_a = fit_basis(z_a[ai])
    zd_c, za_c, di_c, ai_c = _compact_indices(z_d, z_a, di, ai)
    xd = basis_d.transform(zd_c)
    xa = basis_a.transform(za_c)
    n_d, kd = xd.shape
    n_a, ka = xa.shape
    n_pairs = len(y)
    yf = y.astype(np.float64)
    inv_n = 1.0 / n_pairs
    ones_d = np.ones(n_d, dtype=np.float64)
    ones_a = np.ones(n_a, dtype=np.float64)
    e_template = csr_matrix(
        (np.zeros(n_pairs, dtype=np.float64), (di_c, ai_c)), (n_d, n_a)
    )

    x0 = np.zeros(kd + ka + kd * ka + 1, dtype=np.float64)
    p0 = float(np.clip(yf.mean(), 1e-12, 1.0 - 1e-12))
    x0[-1] = float(np.log(p0 / (1.0 - p0)))

    def loss_and_grad(theta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        w_d = theta[:kd]
        w_a = theta[kd : kd + ka]
        w_bi = theta[kd + ka : kd + ka + kd * ka].reshape(kd, ka)
        b = float(theta[-1])
        u = xd @ w_bi
        cross = np.einsum("ij,ij->i", u[di_c], xa[ai_c])
        sd = xd @ w_d
        sa = xa @ w_a
        logits = sd[di_c] + sa[ai_c] + cross + b
        loss = float(np.mean(np.logaddexp(0.0, logits) - yf * logits))
        e_template.data = (expit(logits) - yf) * inv_n
        g_d = xd.T @ (e_template @ ones_a)
        g_a = xa.T @ (e_template.T @ ones_d)
        g_bi = xd.T @ (e_template @ xa)
        g_b = float(e_template.data.sum())
        grad = np.empty_like(theta)
        grad[:kd] = g_d
        grad[kd : kd + ka] = g_a
        grad[kd + ka : kd + ka + kd * ka] = g_bi.ravel()
        grad[-1] = g_b
        return loss, grad

    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B")
    theta = res.x
    w_d = theta[:kd].copy()
    w_a = theta[kd : kd + ka].copy()
    w_bi = theta[kd + ka : kd + ka + kd * ka].reshape(kd, ka).copy()
    b = float(theta[-1])
    return (
        BilinearPairModel(
            basis_d=basis_d,
            basis_a=basis_a,
            w_d=w_d,
            w_a=w_a,
            w_bi=w_bi,
            b=b,
        ),
        float(np.linalg.norm(w_bi)),
    )


def _donor_top1_acc(
    di: NDArray[np.int64], y: NDArray[np.int8], scores: NDArray[np.float64]
) -> float:
    order = np.argsort(di, kind="mergesort")
    ds = di[order]
    ys = y[order]
    ss = scores[order]
    breaks = np.flatnonzero(ds[1:] != ds[:-1]) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(ds)]))
    hits = 0.0
    total = 0
    for s, e in zip(starts, ends, strict=True):
        yg = ys[s:e]
        n_pos = int(yg.sum())
        if n_pos == 0 or n_pos == e - s:
            continue
        total += 1
        sg = ss[s:e]
        hits += float(yg[sg == float(np.max(sg))].mean())
    return hits / total if total > 0 else float("nan")


def _metrics(
    y: NDArray[np.int8],
    logits: NDArray[np.float64],
    llr: NDArray[np.float64] | None = None,
) -> dict[str, float]:
    probs = expit(logits)
    pos = y == 1
    pred = logits > 0.0
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & ~pos))
    fn = int(np.sum(~pred & pos))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0.0 else 0.0
    llr_f1 = float("nan")
    if llr is not None:
        lp = llr > 0.0
        ltp = int(np.sum(lp & pos))
        lfp = int(np.sum(lp & ~pos))
        lfn = int(np.sum(~lp & pos))
        lpr = ltp / (ltp + lfp) if (ltp + lfp) > 0 else 0.0
        lrc = ltp / (ltp + lfn) if (ltp + lfn) > 0 else 0.0
        llr_f1 = 2.0 * lpr * lrc / (lpr + lrc) if (lpr + lrc) > 0.0 else 0.0
    auc = (
        float(roc_auc_score(y, logits)) if 0 < int(pos.sum()) < len(y) else float("nan")
    )
    ap = (
        float(average_precision_score(y, logits))
        if 0 < int(pos.sum()) < len(y)
        else float("nan")
    )
    ll = float(log_loss(y, np.clip(probs, 1e-15, 1.0 - 1e-15), labels=[0, 1]))
    return {
        "n": float(len(y)),
        "pos": float(pos.sum()),
        "auc": auc,
        "ap": ap,
        "f1": f1,
        "prec": prec,
        "rec": rec,
        "llr_f1": llr_f1,
        "logloss": ll,
    }


def _print_row(label: str, m: dict[str, float], top1: float | None = None) -> None:
    extra = f" top1={top1 * 100:5.2f}%" if top1 is not None else ""
    llr_txt = f" LLR0_F1={m['llr_f1'] * 100:5.2f}%" if not np.isnan(m["llr_f1"]) else ""
    print(
        f"  {label:<24s} n={int(m['n']):7d} pos={int(m['pos']):6d} "
        f"AUC={m['auc']:.4f} AP={m['ap']:.4f} "
        f"F1={m['f1'] * 100:5.2f}% P={m['prec'] * 100:5.2f}% R={m['rec'] * 100:5.2f}%"
        f"{llr_txt}{extra} LL={m['logloss']:.4f}",
        flush=True,
    )


def evaluate_task_a(ds: PairDataset, name: str) -> None:
    pair_folds = ds.folds[ds.locus_of_pair]
    n_pairs = len(ds.labels)
    ov_bound = max(ds.sizes) + 3
    disjoint_mask = ds.lengths > ov_bound
    overlap_mask = ~disjoint_mask

    model_names = (
        "prior_only",
        "site_add_oas",
        "joint_oas_qda",
        "add_logreg",
        "bilinear_logreg",
        "site_add_oas_disj",
        "joint_oas_disj",
        "add_logreg_disj",
        "bilinear_disj",
    )
    oof_logit = {k: np.zeros(n_pairs, dtype=np.float64) for k in model_names}
    oof_llr = {k: np.zeros(n_pairs, dtype=np.float64) for k in model_names}
    sh_pos_max = 0.0
    sh_neg_max = 0.0
    sh_d_pos_max = 0.0
    sh_d_neg_max = 0.0
    rank_info = (0, 0, 0)

    for fold in range(STUDY_FOLDS):
        tr = pair_folds != fold
        te = pair_folds == fold
        if not np.any(tr) or not np.any(te):
            continue
        di_tr, ai_tr, y_tr = ds.di[tr], ds.ai[tr], ds.labels[tr]
        di_te, ai_te = ds.di[te], ds.ai[te]
        prior_odds = float(
            np.log(max(int(y_tr.sum()), 1) / max(int((y_tr == 0).sum()), 1))
        )
        oof_logit["prior_only"][te] = prior_odds

        oas_m, (sh_p, sh_n) = fit_pair_oas_qda(ds.z_d, ds.z_a, di_tr, ai_tr, y_tr)
        sh_pos_max = max(sh_pos_max, sh_p)
        sh_neg_max = max(sh_neg_max, sh_n)
        rank_info = (
            oas_m.donor.basis.dim,
            oas_m.acceptor.basis.dim,
            oas_m.joint.basis.dim,
        )
        oof_llr["site_add_oas"][te] = oas_m.score_additive_llr(
            ds.z_d, ds.z_a, di_te, ai_te
        )
        oof_logit["site_add_oas"][te] = oof_llr["site_add_oas"][te] + prior_odds
        oof_llr["joint_oas_qda"][te] = oas_m.score_joint_llr(
            ds.z_d, ds.z_a, di_te, ai_te
        )
        oof_logit["joint_oas_qda"][te] = oof_llr["joint_oas_qda"][te] + prior_odds

        add_lr = fit_additive_logreg(ds.z_d, ds.z_a, di_tr, ai_tr, y_tr)
        oof_logit["add_logreg"][te] = add_lr.logit(ds.z_d, ds.z_a, di_te, ai_te)
        oof_llr["add_logreg"][te] = oof_logit["add_logreg"][te] - prior_odds

        bi_lr, _ = fit_bilinear_logreg(ds.z_d, ds.z_a, di_tr, ai_tr, y_tr)
        oof_logit["bilinear_logreg"][te] = bi_lr.logit(ds.z_d, ds.z_a, di_te, ai_te)
        oof_llr["bilinear_logreg"][te] = oof_logit["bilinear_logreg"][te] - prior_odds

        tr_d = tr & disjoint_mask
        if int(ds.labels[tr_d].sum()) > 2 * ds.z_d.shape[1]:
            di_td, ai_td, y_td = ds.di[tr_d], ds.ai[tr_d], ds.labels[tr_d]
            p_d = float(
                np.log(max(int(y_td.sum()), 1) / max(int((y_td == 0).sum()), 1))
            )
            oas_d, (sh_dp, sh_dn) = fit_pair_oas_qda(ds.z_d, ds.z_a, di_td, ai_td, y_td)
            sh_d_pos_max = max(sh_d_pos_max, sh_dp)
            sh_d_neg_max = max(sh_d_neg_max, sh_dn)
            oof_llr["site_add_oas_disj"][te] = oas_d.score_additive_llr(
                ds.z_d, ds.z_a, di_te, ai_te
            )
            oof_logit["site_add_oas_disj"][te] = oof_llr["site_add_oas_disj"][te] + p_d
            oof_llr["joint_oas_disj"][te] = oas_d.score_joint_llr(
                ds.z_d, ds.z_a, di_te, ai_te
            )
            oof_logit["joint_oas_disj"][te] = oof_llr["joint_oas_disj"][te] + p_d
            add_d = fit_additive_logreg(ds.z_d, ds.z_a, di_td, ai_td, y_td)
            oof_logit["add_logreg_disj"][te] = add_d.logit(ds.z_d, ds.z_a, di_te, ai_te)
            oof_llr["add_logreg_disj"][te] = oof_logit["add_logreg_disj"][te] - p_d
            bi_d, _ = fit_bilinear_logreg(ds.z_d, ds.z_a, di_td, ai_td, y_td)
            oof_logit["bilinear_disj"][te] = bi_d.logit(ds.z_d, ds.z_a, di_te, ai_te)
            oof_llr["bilinear_disj"][te] = oof_logit["bilinear_disj"][te] - p_d

    print(
        f"\n=== {name} | Task A: true-5ss x true-3ss locus pairs "
        f"(loci={len(ds.loci)}, raw_d={ds.z_d.shape[1]}, ranks={rank_info}, "
        f"OAS_joint=({sh_pos_max:.3f},{sh_neg_max:.3f})/"
        f"({sh_d_pos_max:.3f},{sh_d_neg_max:.3f}), disjoint>{ov_bound}bp) ===",
        flush=True,
    )
    for subset_name, mask, keys in (
        (
            "ALL",
            np.ones(n_pairs, dtype=bool),
            (
                "prior_only",
                "site_add_oas",
                "joint_oas_qda",
                "add_logreg",
                "bilinear_logreg",
            ),
        ),
        (
            f"OVERLAP(<={ov_bound}bp)",
            overlap_mask,
            (
                "prior_only",
                "site_add_oas",
                "joint_oas_qda",
                "add_logreg",
                "bilinear_logreg",
            ),
        ),
        (
            f"DISJOINT(>{ov_bound}bp)",
            disjoint_mask,
            (
                "prior_only",
                "site_add_oas_disj",
                "joint_oas_disj",
                "add_logreg_disj",
                "bilinear_disj",
            ),
        ),
    ):
        if int(mask.sum()) == 0 or int(ds.labels[mask].sum()) == 0:
            continue
        print(f" [{subset_name}]", flush=True)
        for key in keys:
            t1 = _donor_top1_acc(ds.di[mask], ds.labels[mask], oof_logit[key][mask])
            _print_row(
                key,
                _metrics(ds.labels[mask], oof_logit[key][mask], oof_llr[key][mask]),
                top1=t1,
            )


def evaluate_task_b(ds: PairDataset, name: str) -> None:
    ov_bound = max(ds.sizes) + 3
    rev_cache: dict[str, NDArray[np.uint8]] = {}
    locus_data: list[
        tuple[
            NDArray[np.int64],
            NDArray[np.int64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.int8],
            NDArray[np.int8],
        ]
    ] = []

    for locus in ds.loci:
        fwd = ds.genome[locus.contig]
        if locus.strand == 0:
            seq = fwd
        else:
            if locus.contig not in rev_cache:
                rev_cache[locus.contig] = haar._revcomp(fwd)
            seq = rev_cache[locus.contig]
        sub = seq[locus.start : locus.end]
        if len(sub) < MIN_INTRON_LEN:
            empty_i = np.empty(0, dtype=np.int64)
            empty_f = np.empty((0, ds.z_d.shape[1]), dtype=np.float64)
            empty_y = np.empty(0, dtype=np.int8)
            locus_data.append((empty_i, empty_i, empty_f, empty_f, empty_y, empty_y))
            continue
        d_pos = np.flatnonzero((sub[:-1] == 2) & (sub[1:] == 3)) + locus.start
        a_pos = np.flatnonzero((sub[:-1] == 0) & (sub[1:] == 2)) + 2 + locus.start
        d_true = np.isin(d_pos, locus.true_donors).astype(np.int8)
        a_true = np.isin(a_pos, locus.true_acceptors).astype(np.int8)
        zd = haar.eval_wavelet_features(
            seq, d_pos, sizes=ds.sizes, mapping=ds.mapping, excise=True
        ).astype(np.float64)
        za = haar.eval_wavelet_features(
            seq, a_pos - 2, sizes=ds.sizes, mapping=ds.mapping, excise=True
        ).astype(np.float64)
        locus_data.append((d_pos, a_pos, zd, za, d_true, a_true))

    pair_folds = ds.folds[ds.locus_of_pair]
    total_true_introns = 0
    captured_true_introns = 0
    total_true_d = 0
    captured_true_d = 0
    total_true_a = 0
    captured_true_a = 0
    cand_y: list[NDArray[np.int8]] = []
    cand_len: list[NDArray[np.int64]] = []
    cand_kind: list[NDArray[np.int8]] = []
    cand_site_only: list[NDArray[np.float64]] = []
    cand_site_x_add_oas: list[NDArray[np.float64]] = []
    cand_site_x_oas_qda: list[NDArray[np.float64]] = []
    cand_site_x_bi: list[NDArray[np.float64]] = []

    def to_logit(p: NDArray[np.float64]) -> NDArray[np.float64]:
        pc = np.clip(p, 1e-15, 1.0 - 1e-15)
        return np.log(pc / (1.0 - pc))

    for fold in range(STUDY_FOLDS):
        tr_loci = [i for i, f in enumerate(ds.folds) if f != fold]
        te_loci = [i for i, f in enumerate(ds.folds) if f == fold]
        if not tr_loci or not te_loci:
            continue
        xd_tr = np.vstack([locus_data[i][2] for i in tr_loci if len(locus_data[i][2])])
        yd_tr = np.concatenate(
            [locus_data[i][4] for i in tr_loci if len(locus_data[i][4])]
        )
        xa_tr = np.vstack([locus_data[i][3] for i in tr_loci if len(locus_data[i][3])])
        ya_tr = np.concatenate(
            [locus_data[i][5] for i in tr_loci if len(locus_data[i][5])]
        )
        m_d = fit_site_logreg(xd_tr, yd_tr)
        m_a = fit_site_logreg(xa_tr, ya_tr)

        tr_p = pair_folds != fold
        di_tr, ai_tr, y_tr = ds.di[tr_p], ds.ai[tr_p], ds.labels[tr_p]
        oas_m, _ = fit_pair_oas_qda(ds.z_d, ds.z_a, di_tr, ai_tr, y_tr)
        pair_bi, _ = fit_bilinear_logreg(ds.z_d, ds.z_a, di_tr, ai_tr, y_tr)

        for li in te_loci:
            d_pos, a_pos, zd, za, d_true, a_true = locus_data[li]
            if len(d_pos) == 0 or len(a_pos) == 0:
                continue
            ld = m_d.logit(zd)
            la = m_a.logit(za)
            pd = expit(ld)
            pa = expit(la)
            kd = np.flatnonzero(ld > 0.0)
            ka = np.flatnonzero(la > 0.0)
            total_true_d += int(d_true.sum())
            captured_true_d += int(d_true[kd].sum())
            total_true_a += int(a_true.sum())
            captured_true_a += int(a_true[ka].sum())
            locus = ds.loci[li]
            total_true_introns += len(locus.true_introns)
            kd_set = {int(d_pos[idx]) for idx in kd}
            ka_set = {int(a_pos[idx]) for idx in ka}
            captured_true_introns += sum(
                1 for d_v, a_v in locus.true_introns if d_v in kd_set and a_v in ka_set
            )
            if len(kd) == 0 or len(ka) == 0:
                continue
            dc = d_pos[kd]
            ac = a_pos[ka]
            d_idx_list: list[int] = []
            a_idx_list: list[int] = []
            y_list: list[int] = []
            len_list: list[int] = []
            kind_list: list[int] = []
            for i_local, d_val_raw in enumerate(dc):
                d_val = int(d_val_raw)
                j0 = int(np.searchsorted(ac, d_val + MIN_INTRON_LEN, side="left"))
                if j0 >= len(ac):
                    continue
                dt = int(d_true[kd[i_local]])
                for j_local in range(j0, len(ac)):
                    a_val = int(ac[j_local])
                    at = int(a_true[ka[j_local]])
                    is_pos = 1 if (d_val, a_val) in locus.true_introns else 0
                    if is_pos:
                        kind = 0
                    elif dt and at:
                        kind = 1
                    elif dt or at:
                        kind = 2
                    else:
                        kind = 3
                    d_idx_list.append(i_local)
                    a_idx_list.append(j_local)
                    y_list.append(is_pos)
                    len_list.append(a_val - d_val)
                    kind_list.append(kind)
            if not y_list:
                continue
            di_loc = np.array(d_idx_list, dtype=np.int64)
            ai_loc = np.array(a_idx_list, dtype=np.int64)
            zd_c = zd[kd]
            za_c = za[ka]
            p_site = np.clip(pd[kd[di_loc]] * pa[ka[ai_loc]], 1e-15, 1.0 - 1e-15)
            p_add_oas = expit(oas_m.score_additive_logit(zd_c, za_c, di_loc, ai_loc))
            p_oas = expit(oas_m.score_joint_logit(zd_c, za_c, di_loc, ai_loc))
            p_bi = expit(pair_bi.logit(zd_c, za_c, di_loc, ai_loc))

            cand_y.append(np.array(y_list, dtype=np.int8))
            cand_len.append(np.array(len_list, dtype=np.int64))
            cand_kind.append(np.array(kind_list, dtype=np.int8))
            cand_site_only.append(to_logit(p_site))
            cand_site_x_add_oas.append(to_logit(p_site * p_add_oas))
            cand_site_x_oas_qda.append(to_logit(p_site * p_oas))
            cand_site_x_bi.append(to_logit(p_site * p_bi))

    y_all = np.concatenate(cand_y)
    len_all = np.concatenate(cand_len)
    kind_all = np.concatenate(cand_kind)
    scores = {
        "site_only": np.concatenate(cand_site_only),
        "site_x_add_oas": np.concatenate(cand_site_x_add_oas),
        "site_x_oas_qda": np.concatenate(cand_site_x_oas_qda),
        "site_x_bilinear": np.concatenate(cand_site_x_bi),
    }

    print(
        f"\n=== {name} | Task B: full-locus GT x AG candidates (site logit > 0) ===",
        flush=True,
    )
    print(
        f"  site recall ceiling: 5ss={captured_true_d}/{total_true_d} "
        f"({100.0 * captured_true_d / max(total_true_d, 1):.2f}%), "
        f"3ss={captured_true_a}/{total_true_a} "
        f"({100.0 * captured_true_a / max(total_true_a, 1):.2f}%), "
        f"introns={captured_true_introns}/{total_true_introns} "
        f"({100.0 * captured_true_introns / max(total_true_introns, 1):.2f}%)",
        flush=True,
    )
    print(
        f"  candidates: total={len(y_all)} "
        f"pos={int((kind_all == 0).sum())} "
        f"mismatch={int((kind_all == 1).sum())} "
        f"half_decoy={int((kind_all == 2).sum())} "
        f"full_decoy={int((kind_all == 3).sum())}",
        flush=True,
    )
    for subset_name, mask in (
        ("ALL_CANDIDATES", np.ones(len(y_all), dtype=bool)),
        ("POS_VS_MISMATCH", (kind_all == 0) | (kind_all == 1)),
        (f"DISJOINT(>{ov_bound}bp)", len_all > ov_bound),
    ):
        if int(mask.sum()) == 0 or int(y_all[mask].sum()) == 0:
            continue
        print(f" [{subset_name}]", flush=True)
        for key, arr in scores.items():
            _print_row(key, _metrics(y_all[mask], arr[mask]))


def train_and_save(ds: PairDataset, out_path: Path, model_kind: str) -> None:
    if model_kind == "bilinear":
        model, w_norm = fit_bilinear_logreg(ds.z_d, ds.z_a, ds.di, ds.ai, ds.labels)
        np.savez(
            out_path,
            kind=np.array([model_kind]),
            sizes=np.array(ds.sizes, dtype=np.int64),
            mapping=np.array(["ortho" if ds.mapping is None else ds.mapping]),
            mean_d=model.basis_d.mean,
            proj_d=model.basis_d.proj,
            mean_a=model.basis_a.mean,
            proj_a=model.basis_a.proj,
            w_d=model.w_d,
            w_a=model.w_a,
            w_bi=model.w_bi,
            b=np.array([model.b], dtype=np.float64),
        )
        print(f"saved {model_kind} model to {out_path} (||W||={w_norm:.4f})")
    elif model_kind == "oas_qda":
        model, (sh_p, sh_n) = fit_pair_oas_qda(ds.z_d, ds.z_a, ds.di, ds.ai, ds.labels)
        np.savez(
            out_path,
            kind=np.array([model_kind]),
            sizes=np.array(ds.sizes, dtype=np.int64),
            mapping=np.array(["ortho" if ds.mapping is None else ds.mapping]),
            mean=model.joint.basis.mean,
            proj=model.joint.basis.proj,
            mu_pos=model.joint.mu_pos,
            mu_neg=model.joint.mu_neg,
            prec_pos=model.joint.prec_pos,
            prec_neg=model.joint.prec_neg,
            logdet_pos=np.array([model.joint.logdet_pos], dtype=np.float64),
            logdet_neg=np.array([model.joint.logdet_neg], dtype=np.float64),
            log_prior_odds=np.array([model.joint.log_prior_odds], dtype=np.float64),
        )
        print(
            f"saved {model_kind} model to {out_path} "
            f"(OAS_joint=({sh_p:.4f},{sh_n:.4f}))"
        )
    else:
        raise ValueError(f"Unsupported model kind: {model_kind}")


def predict_from_npz(
    model_path: Path, z_d: NDArray[np.float64], z_a: NDArray[np.float64]
) -> NDArray[np.float64]:
    with np.load(model_path, allow_pickle=False) as data:
        kind = str(data["kind"][0])
        if kind == "bilinear":
            xd = (z_d - data["mean_d"]) @ data["proj_d"]
            xa = (z_a - data["mean_a"]) @ data["proj_a"]
            cross = np.einsum("ij,ij->i", xd @ data["w_bi"], xa)
            logits = xd @ data["w_d"] + xa @ data["w_a"] + cross + float(data["b"][0])
            return expit(logits)
        if kind == "oas_qda":
            xw = (np.hstack((z_d, z_a)) - data["mean"]) @ data["proj"]
            dp = xw - data["mu_pos"]
            dn = xw - data["mu_neg"]
            qp = np.einsum("ij,jk,ik->i", dp, data["prec_pos"], dp)
            qn = np.einsum("ij,jk,ik->i", dn, data["prec_neg"], dn)
            logits = 0.5 * (
                (qn - qp)
                + (float(data["logdet_neg"][0]) - float(data["logdet_pos"][0]))
            ) + float(data["log_prior_odds"][0])
            return expit(logits)
        raise ValueError(f"Unsupported saved model kind: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", type=Path)
    parser.add_argument("--gff", type=Path)
    parser.add_argument("-w", "--sizes", default=",".join(map(str, RUST_DEFAULT_SIZES)))
    parser.add_argument(
        "-m", "--mapping", choices=("ortho", "MK", "WS", "RY"), default="ortho"
    )
    parser.add_argument("--task-b", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument(
        "--model-kind", choices=("oas_qda", "bilinear"), default="oas_qda"
    )
    args = parser.parse_args()
    sizes = haar.parse_sizes(args.sizes)
    mapping = haar.normalize_mapping(args.mapping)

    if args.fasta is not None and args.gff is not None:
        targets = [(args.gff.stem, args.fasta, args.gff)]
    elif args.fasta is None and args.gff is None:
        data_dir = Path("data")
        targets = [
            (gff.stem.removeprefix("truth."), gff.with_suffix(".fasta"), gff)
            for gff in sorted(data_dir.glob("truth.*.gff3"))
        ]
    else:
        parser.error("Provide both --fasta and --gff, or neither.")

    for name, fasta, gff in targets:
        ds = build_pair_dataset(fasta, gff, sizes=sizes, mapping=mapping)
        evaluate_task_a(ds, name)
        if args.task_b:
            evaluate_task_b(ds, name)
        if args.save is not None:
            if len(targets) != 1:
                parser.error("--save requires a single --fasta/--gff pair.")
            train_and_save(ds, args.save, args.model_kind)


if __name__ == "__main__":
    main()
