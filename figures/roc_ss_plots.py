#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wavelet_signal
from _plot import (
    SITE_KEYS,
    SPECIES_5,
    add_wavelet_args,
    config_from_args,
    save_fig,
    style_axis,
)
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

HIDDEN = 32
KERNEL = 9
KERNEL_R = KERNEL // 2
DILATIONS: tuple[int, ...] = (1, 4, 16, 64)
HALO = KERNEL_R * sum(DILATIONS)
STRIP_LEN = 2 * HALO + 1
EPOCHS = 12
MIN_STEPS = 200
BATCH = 256
LR_MAX = 3e-3
LR_MIN = 1e-4
WD = 1e-2
DEGEN_LOGIT = 30.0
EPS = 1e-12
GELU_C = 0.797_884_560_802_865_4
GELU_K = 0.044_715
U64_MASK = (1 << 64) - 1


@dataclass
class CnnBlock:
    dw: NDArray[np.float64]
    pw: NDArray[np.float64]
    pb: NDArray[np.float64]


@dataclass
class CnnParams:
    w1: NDArray[np.float64]
    b1: NDArray[np.float64]
    blks: list[CnnBlock]
    w2: NDArray[np.float64]
    b2: NDArray[np.float64]


@dataclass(frozen=True)
class StripSplit:
    x: NDArray[np.float32]
    valid: NDArray[np.bool_]
    y: NDArray[np.int8]


def sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    pos = x >= 0.0
    out = np.empty_like(x)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def gelu(z: NDArray[np.float64]) -> NDArray[np.float64]:
    return 0.5 * z * (1.0 + np.tanh(GELU_C * (z + GELU_K * z * z * z)))


def gelu_grad(z: NDArray[np.float64]) -> NDArray[np.float64]:
    z2 = z * z
    t = np.tanh(GELU_C * (z + GELU_K * z * z2))
    return 0.5 * (1.0 + t + z * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * GELU_K * z2))


def rng_u64(state: list[int]) -> int:
    s = (state[0] + 0x9E37_79B9_7F4A_7C15) & U64_MASK
    state[0] = s
    z = ((s ^ (s >> 30)) * 0xBF58_476D_1CE4_E5B9) & U64_MASK
    z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & U64_MASK
    return z ^ (z >> 31)


def rng_normal(state: list[int]) -> float:
    u1 = max(((rng_u64(state) >> 11) + 0.5) / float(1 << 53), 1e-30)
    u2 = ((rng_u64(state) >> 11) + 0.5) / float(1 << 53)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(math.tau * u2)


def shuffle_indices(state: list[int], n: int) -> list[int]:
    order = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng_u64(state) % (i + 1)
        order[i], order[j] = order[j], order[i]
    return order


def init_params(
    dim: int,
    total: int,
    pos: tuple[int, int],
    seed: int = 42,
) -> CnnParams:
    state = [seed & U64_MASK]
    s1 = math.sqrt(2.0 / float(max(dim, 1)))
    w1 = np.array(
        [rng_normal(state) * s1 for _ in range(dim * HIDDEN)], dtype=np.float64
    ).reshape(dim, HIDDEN)
    blks: list[CnnBlock] = []
    sdw = math.sqrt(0.25 / float(KERNEL))
    spw = math.sqrt(0.25 / float(HIDDEN))
    for _ in DILATIONS:
        dw = np.array(
            [rng_normal(state) * sdw for _ in range(KERNEL * HIDDEN)], dtype=np.float64
        ).reshape(KERNEL, HIDDEN)
        dw[KERNEL_R] += 0.5
        pw = np.array(
            [rng_normal(state) * spw for _ in range(HIDDEN * HIDDEN)], dtype=np.float64
        ).reshape(HIDDEN, HIDDEN)
        blks.append(CnnBlock(dw=dw, pw=pw, pb=np.zeros(HIDDEN, dtype=np.float64)))
    s2 = math.sqrt(1.0 / float(HIDDEN))
    w2 = np.array(
        [rng_normal(state) * s2 for _ in range(HIDDEN * 2)], dtype=np.float64
    ).reshape(HIDDEN, 2)
    b2 = np.array(
        [
            -DEGEN_LOGIT
            if total == 0 or p == 0
            else (
                DEGEN_LOGIT
                if p >= total
                else max(
                    -DEGEN_LOGIT,
                    min(DEGEN_LOGIT, math.log((p / total) / (1.0 - p / total))),
                )
            )
            for p in pos
        ],
        dtype=np.float64,
    )
    return CnnParams(
        w1=w1,
        b1=np.zeros(HIDDEN, dtype=np.float64),
        blks=blks,
        w2=w2,
        b2=b2,
    )


def step_dw(h: NDArray[np.float64], dw: NDArray[np.float64]) -> NDArray[np.float64]:
    t_out = (h.shape[1] - KERNEL) // 4 + 1
    out = np.zeros((h.shape[0], t_out, HIDDEN), dtype=np.float64)
    for m in range(KERNEL):
        out += h[:, m : m + 4 * t_out : 4, :] * dw[m]
    return out


def extract_wavelet_strips(
    codes: NDArray[np.uint8],
    targets: Sequence[int] | NDArray[np.int64],
    cfg: wavelet_signal.WaveletConfig = wavelet_signal.DEFAULT_WAVELET_CONFIG,
    radius: int = HALO,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    cfg.validate()
    strip_out = 2 * radius + 1
    dim = cfg.dim()
    t = np.asarray(targets, dtype=np.int64)
    n = len(t)
    if n == 0:
        return (
            np.empty((0, strip_out, dim), dtype=np.float32),
            np.empty((0, strip_out), dtype=np.bool_),
        )

    n_sites = max(len(codes) - 1, 0)
    site_pos = t[:, None] + np.arange(-radius, radius + 1, dtype=np.int64)
    valid = (site_pos >= 0) & (site_pos < n_sites)

    max_w = cfg.max_window()
    max_left = (max_w - 1) // 2
    strip_len = strip_out + max_w - 1
    pairs = cfg.valid_pairs()
    map_dim = len(pairs) * 2

    carriers: dict[
        tuple[int, int],
        tuple[
            NDArray[np.complex128] | None,
            list[tuple[int, int, int, float | NDArray[np.complex128]]],
        ],
    ] = {}
    u_arr = np.arange(strip_len, dtype=np.float64)
    for pair_idx, (w, m) in enumerate(pairs):
        left_shift = (w - 1) // 2
        a0 = max_left - left_shift
        inv_sqrt_w = 1.0 / math.sqrt(float(w))
        if m == 0:
            key = (0, 1)
            fwd: NDArray[np.complex128] | None = None
            tw: float | NDArray[np.complex128] = inv_sqrt_w
        else:
            g = math.gcd(w, m)
            key = (m // g, w // g)
            if key not in carriers:
                ang_f = 2.0 * math.pi * key[0] * u_arr / float(key[1])
                fwd = np.cos(ang_f) + 1j * np.sin(ang_f)
            else:
                fwd = carriers[key][0]
            r_idx = np.arange(a0, a0 + strip_out, dtype=np.float64)
            ang_t = -2.0 * math.pi * m * (r_idx + (w - 1) / 2.0) / float(w)
            tw = (np.cos(ang_t) + 1j * np.sin(ang_t)) * inv_sqrt_w
        if key not in carriers:
            carriers[key] = (fwd, [])
        carriers[key][1].append((pair_idx * 2, w, a0, tw))

    out = np.zeros((n, strip_out, dim), dtype=np.float32)
    rel = np.arange(strip_len, dtype=np.int64) - radius - max_left
    seq_len = len(codes)
    step_n = 256

    for lo in range(0, n, step_n):
        hi = min(n, lo + step_n)
        bs = hi - lo
        if seq_len == 0:
            win = np.full((bs, strip_len), 4, dtype=np.uint8)
        else:
            pos = t[lo:hi, None] + rel[None, :]
            in_bounds = (pos >= 0) & (pos < seq_len)
            win = np.where(
                in_bounds,
                codes[np.clip(pos, 0, seq_len - 1)],
                np.uint8(4),
            )
        pref = np.zeros((bs, strip_len + 1), dtype=np.complex128)
        for mi, mapping in enumerate(wavelet_signal.ALL_MAPPINGS):
            sig = wavelet_signal.map_table(mapping)[win]
            map_off = mi * map_dim
            for fwd_c, kernels in carriers.values():
                mod = sig if fwd_c is None else sig * fwd_c[None, :]
                np.cumsum(mod, axis=1, out=pref[:, 1:])
                for col_off, w, a0, tw_k in kernels:
                    diff = (
                        pref[:, a0 + w : a0 + w + strip_out]
                        - pref[:, a0 : a0 + strip_out]
                    )
                    c = diff * tw_k
                    col = map_off + col_off
                    out[lo:hi, :, col] = c.real
                    out[lo:hi, :, col + 1] = c.imag

    out[~valid] = 0.0
    return out, valid


def extract_site_strips(
    names: Sequence[str],
    genome: dict[str, NDArray[np.uint8]],
    reqs: Sequence[tuple[int, int, int, tuple[int, int]]],
    cfg: wavelet_signal.WaveletConfig,
) -> StripSplit:
    dim = cfg.dim()
    if not reqs:
        return StripSplit(
            x=np.empty((0, STRIP_LEN, dim), dtype=np.float32),
            valid=np.empty((0, STRIP_LEN), dtype=np.bool_),
            y=np.empty((0, 2), dtype=np.int8),
        )
    grouped: dict[tuple[int, int], list[tuple[int, tuple[int, int]]]] = defaultdict(list)
    for cid, strand, pos, lbl in reqs:
        grouped[(cid, strand)].append((pos, lbl))
    xs, vs, ys = [], [], []
    for (cid, strand), pts in sorted(grouped.items()):
        tx = (
            genome[names[cid]]
            if strand == 0
            else wavelet_signal.revcomp(genome[names[cid]])
        )
        x_part, v_part = extract_wavelet_strips(tx, [p for p, _ in pts], cfg=cfg)
        xs.append(x_part)
        vs.append(v_part)
        ys.append(np.asarray([lbl for _, lbl in pts], dtype=np.int8))
    return StripSplit(
        x=np.concatenate(xs, axis=0),
        valid=np.concatenate(vs, axis=0),
        y=np.concatenate(ys, axis=0),
    )


def forward_logits(
    params: CnnParams,
    x: NDArray[np.floating],
    valid: NDArray[np.bool_],
) -> NDArray[np.float64]:
    n, t_len, dim = x.shape
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)
    out = np.empty((n, 2), dtype=np.float64)
    for lo in range(0, n, BATCH):
        hi = min(n, lo + BATCH)
        bs = hi - lo
        xb = x[lo:hi].astype(np.float64, copy=False)
        vm = valid[lo:hi, :, None]
        h = gelu((xb.reshape(-1, dim) @ params.w1 + params.b1).reshape(bs, t_len, HIDDEN)) * vm
        for blk in params.blks:
            t_out = (h.shape[1] - KERNEL) // 4 + 1
            sl = slice(KERNEL_R, KERNEL_R + 4 * t_out, 4)
            u = step_dw(h, blk.dw)
            vm = vm[:, sl, :]
            h = (h[:, sl, :] + gelu((u.reshape(-1, HIDDEN) @ blk.pw + blk.pb).reshape(bs, t_out, HIDDEN))) * vm
        out[lo:hi] = h[:, 0, :] @ params.w2 + params.b2
    return out


def predict_cnn(
    params: CnnParams,
    x: NDArray[np.floating],
    valid: NDArray[np.bool_],
) -> NDArray[np.float64]:
    return sigmoid(forward_logits(params, x, valid))


def fit_cnn(
    x_fit: NDArray[np.floating],
    valid_fit: NDArray[np.bool_],
    y_fit: NDArray[np.int8],
    seed: int = 42,
) -> CnnParams:
    n, t_len, dim = x_fit.shape
    center_idx = t_len // 2
    center = x_fit[:, center_idx, :].astype(np.float64)
    mean = center.mean(axis=0) if n > 0 else np.zeros(dim, dtype=np.float64)
    sd = center.std(axis=0) if n > 0 else np.zeros(dim, dtype=np.float64)
    inv_sd = np.divide(1.0, sd, out=np.zeros_like(sd), where=(n > 0) & (sd > EPS))

    pos = (int(y_fit[:, 0].sum()), int(y_fit[:, 1].sum())) if n > 0 else (0, 0)
    degen = (
        n == 0 or pos[0] == 0 or pos[0] >= n,
        n == 0 or pos[1] == 0 or pos[1] >= n,
    )
    p = init_params(dim, n, pos, seed=seed)

    if n > 0 and (not degen[0] or not degen[1]):
        params: list[NDArray[np.float64]] = [p.w1, p.b1]
        wds: list[float] = [WD, 0.0]
        for blk in p.blks:
            params.extend([blk.dw, blk.pw, blk.pb])
            wds.extend([WD, WD, 0.0])
        params.extend([p.w2, p.b2])
        wds.extend([WD, 0.0])

        m1 = [np.zeros_like(arr) for arr in params]
        m2 = [np.zeros_like(arr) for arr in params]
        spe = max(1, math.ceil(n / BATCH))
        epochs = max(EPOCHS, math.ceil(MIN_STEPS / spe))
        total_steps = epochs * spe
        ref_sites = max(1, min(n, BATCH))
        step = 0
        rng_state = [seed & U64_MASK]
        y_f = y_fit.astype(np.float64)

        for _ in range(epochs):
            order = shuffle_indices(rng_state, n)
            for i in range(0, n, BATCH):
                idx = order[i : i + BATCH]
                bs = len(idx)
                xb = (x_fit[idx].astype(np.float64) - mean) * inv_sd
                vm = valid_fit[idx, :, None]
                yb = y_f[idx]

                pre0 = (xb.reshape(-1, dim) @ p.w1 + p.b1).reshape(bs, t_len, HIDDEN)
                vms = [vm]
                hs = [gelu(pre0) * vm]
                us: list[NDArray[np.float64]] = []
                pres: list[NDArray[np.float64]] = []
                for blk in p.blks:
                    t_out = (hs[-1].shape[1] - KERNEL) // 4 + 1
                    sl = slice(KERNEL_R, KERNEL_R + 4 * t_out, 4)
                    u = step_dw(hs[-1], blk.dw)
                    pre = (u.reshape(-1, HIDDEN) @ blk.pw + blk.pb).reshape(bs, t_out, HIDDEN)
                    vm_next = vms[-1][:, sl, :]
                    hs.append((hs[-1][:, sl, :] + gelu(pre)) * vm_next)
                    vms.append(vm_next)
                    us.append(u)
                    pres.append(pre)

                h_core = hs[-1][:, 0, :]
                logits = h_core @ p.w2 + p.b2
                d_out = (sigmoid(logits) - yb) / float(bs)
                dw2 = h_core.T @ d_out
                db2 = d_out.sum(axis=0)

                dh = (d_out @ p.w2.T)[:, None, :]

                blk_grads: list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]] = []
                for bi in range(len(DILATIONS) - 1, -1, -1):
                    dh *= vms[bi + 1]
                    t_out = dh.shape[1]
                    d_pre = dh * gelu_grad(pres[bi])
                    dpw = us[bi].reshape(-1, HIDDEN).T @ d_pre.reshape(-1, HIDDEN)
                    dpb = d_pre.sum(axis=(0, 1))
                    d_u = (d_pre.reshape(-1, HIDDEN) @ p.blks[bi].pw.T).reshape(bs, t_out, HIDDEN)
                    dw_b = p.blks[bi].dw
                    h_in = hs[bi]
                    ddw = np.zeros_like(dw_b)
                    dh_in = np.zeros_like(h_in)
                    dh_in[:, KERNEL_R : KERNEL_R + 4 * t_out : 4, :] = dh
                    for m in range(KERNEL):
                        sl = slice(m, m + 4 * t_out, 4)
                        ddw[m] = np.sum(d_u * h_in[:, sl, :], axis=(0, 1))
                        dh_in[:, sl, :] += d_u * dw_b[m]
                    dh = dh_in
                    blk_grads.append((ddw, dpw, dpb))
                blk_grads.reverse()

                dh *= vms[0]
                d_pre0 = dh * gelu_grad(pre0)
                dw1 = xb.reshape(-1, dim).T @ d_pre0.reshape(-1, HIDDEN)
                db1 = d_pre0.sum(axis=(0, 1))

                grads: list[NDArray[np.float64]] = [dw1, db1]
                for g_dw, g_pw, g_pb in blk_grads:
                    grads.extend([g_dw, g_pw, g_pb])
                grads.extend([dw2, db2])

                progress = min(1.0, step / float(max(total_steps, 1)))
                lr = (
                    LR_MIN
                    + 0.5 * (LR_MAX - LR_MIN) * (1.0 + math.cos(math.pi * progress))
                ) * (bs / float(ref_sites))
                step += 1
                bc1 = 1.0 - 0.9**step
                bc2 = 1.0 - 0.999**step
                for k, (arr, g, wd) in enumerate(zip(params, grads, wds, strict=True)):
                    m1[k] = 0.9 * m1[k] + 0.1 * g
                    m2[k] = 0.999 * m2[k] + 0.001 * g * g
                    arr *= 1.0 - lr * wd
                    arr -= lr * (m1[k] / bc1) / (np.sqrt(m2[k] / bc2) + 1e-8)

    for h_idx in range(2):
        if degen[h_idx]:
            p.w2[:, h_idx] = 0.0
            p.b2[h_idx] = DEGEN_LOGIT if (n > 0 and pos[h_idx] >= n) else -DEGEN_LOGIT

    p.w1 *= inv_sd[:, None]
    p.b1 -= mean @ p.w1
    return p


def _merge_labeled_sites(
    donors: Sequence[wavelet_signal.Site],
    acceptors: Sequence[wavelet_signal.Site],
    background: Sequence[wavelet_signal.Site],
) -> list[tuple[int, int, int, tuple[int, int]]]:
    labels: dict[wavelet_signal.Site, list[int]] = {}
    for site in background:
        labels.setdefault(site, [0, 0])
    for site in donors:
        labels.setdefault(site, [0, 0])[0] = 1
    for site in acceptors:
        labels.setdefault(site, [0, 0])[1] = 1
    return [(cid, s, pos, (v[0], v[1])) for (cid, s, pos), v in labels.items()]


def load_ss_strips(
    fasta: wavelet_signal.PathInput,
    gff: wavelet_signal.PathInput,
    fit_samples: int = 5000,
    eval_samples: int = 5000,
    seed: int = 0,
    cfg: wavelet_signal.WaveletConfig = wavelet_signal.DEFAULT_WAVELET_CONFIG,
) -> tuple[StripSplit, StripSplit, StripSplit]:
    genome = wavelet_signal.read_fasta(fasta)
    names = sorted(genome)
    pd, pa, md, ma = wavelet_signal.read_splice_sites(gff, names, genome)
    rng = np.random.default_rng(seed)
    d_fit, d_eval = wavelet_signal._split_fit_eval(
        pd, md, fit_samples, eval_samples, rng
    )
    a_fit, a_eval = wavelet_signal._split_fit_eval(
        pa, ma, fit_samples, eval_samples, rng
    )
    bg_fit, bg_eval = wavelet_signal._sample_bg_pair(
        names,
        genome,
        set(pd) | set(pa),
        set(md) | set(ma),
        bool(md or ma),
        fit_samples,
        eval_samples,
        rng,
    )
    fit_split = extract_site_strips(
        names, genome, _merge_labeled_sites(d_fit, a_fit, bg_fit), cfg
    )
    use_eval = eval_samples > 0 and bool(d_eval or a_eval or bg_eval)
    de, ae, be = (d_eval, a_eval, bg_eval) if use_eval else (d_fit, a_fit, bg_fit)
    donor_eval = extract_site_strips(
        names,
        genome,
        [(*s, (1, 0)) for s in de] + [(*s, (0, 0)) for s in be],
        cfg,
    )
    acceptor_eval = extract_site_strips(
        names,
        genome,
        [(*s, (0, 1)) for s in ae] + [(*s, (0, 0)) for s in be],
        cfg,
    )
    return fit_split, donor_eval, acceptor_eval


def plot_roc(
    out_path: Path,
    datasets: Sequence[tuple[str, str, str, str, str]] = SPECIES_5,
    cfg: wavelet_signal.WaveletConfig = wavelet_signal.DEFAULT_WAVELET_CONFIG,
    fit_samples: int = 5000,
    eval_samples: int = 5000,
    seed: int = 0,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3), sharey=True)
    for ax in axes:
        ax.plot([0.0, 1.0], [0.0, 1.0], color="#888888", lw=0.9, ls="--", zorder=1)
    for key, code, fasta, gff, color in datasets:
        fit_split, donor_eval, acceptor_eval = load_ss_strips(
            fasta,
            gff,
            fit_samples=fit_samples,
            eval_samples=eval_samples,
            seed=seed,
            cfg=cfg,
        )
        params = fit_cnn(fit_split.x, fit_split.valid, fit_split.y, seed=42)
        for head, (ax, eval_split, site_key) in enumerate(
            zip(axes, (donor_eval, acceptor_eval), SITE_KEYS, strict=True)
        ):
            y_target = eval_split.y[:, head]
            probs = predict_cnn(params, eval_split.x, eval_split.valid)[:, head]
            auc = float(roc_auc_score(y_target, probs))
            ap = float(average_precision_score(y_target, probs))
            fpr, tpr, _ = roc_curve(y_target, probs)
            print(
                f"{key:<12} {site_key}  AUROC={auc:.4f}  PR-AUC={ap:.4f}  n_eval={len(y_target):,}",
                flush=True,
            )
            ax.plot(fpr, tpr, color=color, lw=1.6, label=f"{code} ({auc:.3f})")
    for idx, ax in enumerate(axes):
        ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xlabel="False positive rate")
        ax.set_aspect("equal", adjustable="box")
        if idx == 0:
            ax.set_ylabel("True positive rate", fontsize=9)
        ax.legend(loc="lower right", frameon=False, fontsize=8)
        style_axis(ax)
    fig.tight_layout()
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--out", type=Path, default=Path("plots/roc_ss.svg"))
    p.add_argument("--fit-samples", type=int, default=5000)
    p.add_argument("--eval-samples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    add_wavelet_args(p)
    args = p.parse_args()
    plot_roc(
        args.out,
        cfg=config_from_args(args),
        fit_samples=args.fit_samples,
        eval_samples=args.eval_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
