#!/usr/bin/env python3
"""Reproduce tabular experiments from arXiv:2506.09477 (Figures 1-5).

Usage:
  python reproduce_tabular.py

Outputs:
  figures/figure_1.png
  figures/figure_2.png
  figures/figure_3.png
  figures/figure_4.png
  figures/figure_5.png
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Keep matplotlib cache writable in this sandbox.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))

import matplotlib.pyplot as plt


@dataclass
class Curve:
    mean: np.ndarray
    sem: np.ndarray


METHOD_LABELS = {
    "analytic": "analytic gradient",
    "vanilla": "vanilla",
    "vanilla_loo": "vanilla loo",
    "vanilla_incorrect": "vanilla (incorrect)",
    "vr_incorrect": "variance reduced (incorrect)",
    "squared": "squared",
    "varred": "variance reduced",
}

# Colors chosen to follow the paper's visual mapping.
METHOD_COLORS = {
    "analytic": "#e41a1c",  # red
    "vanilla": "#fb8072",  # salmon
    "vanilla_loo": "#4ea1ff",  # blue
    "vanilla_incorrect": "#1f3eff",  # dark blue
    "vr_incorrect": "#2e8b57",  # green
    "squared": "#1e65d6",  # blue
    "varred": "#2e8b57",  # green
}


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z)


def log_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return np.log(np.clip(probs, eps, 1.0))


def kl_pi_ref(pi: np.ndarray, pref: np.ndarray) -> Tuple[float, np.ndarray]:
    log_ratio = log_probs(pi) - log_probs(pref)
    return float(np.sum(pi * log_ratio)), log_ratio


def kl_grad_exact(pi: np.ndarray, log_ratio: np.ndarray) -> np.ndarray:
    expected_l = float(np.dot(pi, log_ratio))
    return pi * (log_ratio - expected_l)


def reward_grad_exact(pi: np.ndarray, reward_vec: np.ndarray) -> np.ndarray:
    expected_r = float(np.dot(pi, reward_vec))
    return pi * (reward_vec - expected_r)


def sem_nan(values: np.ndarray) -> np.ndarray:
    out = np.full(values.shape[1], np.nan, dtype=np.float64)
    for j in range(values.shape[1]):
        col = values[:, j]
        col = col[~np.isnan(col)]
        if col.size == 0:
            continue
        if col.size == 1:
            out[j] = 0.0
        else:
            out[j] = np.std(col, ddof=1) / np.sqrt(col.size)
    return out


def mean_sem(values: np.ndarray) -> Curve:
    mean = np.full(values.shape[1], np.nan, dtype=np.float64)
    for j in range(values.shape[1]):
        col = values[:, j]
        col = col[~np.isnan(col)]
        if col.size > 0:
            mean[j] = np.mean(col)
    return Curve(mean=mean, sem=sem_nan(values))


def moving_average_rows(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    kernel = np.ones(window, dtype=np.float64) / window
    pad = window // 2
    out = np.empty_like(values)
    for i in range(values.shape[0]):
        padded = np.pad(values[i], (pad, pad), mode="edge")
        out[i] = np.convolve(padded, kernel, mode="valid")
    return out


def choose_actions(pi: np.ndarray, n: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = pi.shape[0]
    actions = rng.choice(k, size=n, p=pi)
    one_hot = np.eye(k)[actions]
    q = one_hot - pi
    return actions, one_hot, q


def kl_grad_sample(
    pi: np.ndarray,
    pref: np.ndarray,
    log_ratio: np.ndarray,
    n: int,
    method: str,
    rng: np.random.Generator,
) -> np.ndarray:
    actions, _, q = choose_actions(pi, n, rng)
    l = log_ratio[actions]
    ratio = np.divide(pref[actions], np.clip(pi[actions], 1e-12, 1.0))

    if method == "vanilla":
        return np.mean(l[:, None] * q, axis=0)
    if method == "vanilla_loo":
        if n <= 1:
            return np.mean(l[:, None] * q, axis=0)
        baseline = (np.sum(l) - l) / (n - 1)
        return np.mean((l - baseline)[:, None] * q, axis=0)
    if method == "vanilla_incorrect":
        return np.mean(q, axis=0)
    if method == "vr_incorrect":
        return np.mean((1.0 - ratio)[:, None] * q, axis=0)

    raise ValueError(f"Unknown method: {method}")


def run_fig12(
    num_runs: int,
    n_values: np.ndarray,
    k: int,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, Curve], Dict[str, Curve]]:
    n_max = int(np.max(n_values))
    idx = n_values - 1

    kl_sqerr = {
        "vanilla": np.zeros((num_runs, len(n_values)), dtype=np.float64),
        "varred": np.zeros((num_runs, len(n_values)), dtype=np.float64),
        "squared": np.zeros((num_runs, len(n_values)), dtype=np.float64),
    }
    grad_rmse = {
        "vanilla": np.zeros((num_runs, len(n_values)), dtype=np.float64),
        "vanilla_loo": np.full((num_runs, len(n_values)), np.nan, dtype=np.float64),
        "vanilla_incorrect": np.zeros((num_runs, len(n_values)), dtype=np.float64),
        "vr_incorrect": np.zeros((num_runs, len(n_values)), dtype=np.float64),
    }

    for run in range(num_runs):
        rng = np.random.default_rng(seed + run)

        eps1 = rng.normal(size=k)
        eps2 = rng.normal(size=k)
        pref = softmax(eps1)
        pi = softmax(eps1 + eps2)

        true_kl, log_ratio = kl_pi_ref(pi, pref)
        true_grad = kl_grad_exact(pi, log_ratio)

        actions, one_hot, q = choose_actions(pi, n_max, rng)
        l = log_ratio[actions]
        ratio = np.divide(pref[actions], np.clip(pi[actions], 1e-12, 1.0))

        varred_terms = l + ratio - 1.0
        squared_terms = 0.5 * l**2
        bad_terms = 1.0 - ratio

        ns_full = np.arange(1, n_max + 1)
        cum_l = np.cumsum(l)
        cum_varred = np.cumsum(varred_terms)
        cum_squared = np.cumsum(squared_terms)
        cum_bad = np.cumsum(bad_terms)

        vanilla_kl = cum_l / ns_full
        varred_kl = cum_varred / ns_full
        squared_kl = cum_squared / ns_full

        kl_sqerr["vanilla"][run] = (vanilla_kl[idx] - true_kl) ** 2
        kl_sqerr["varred"][run] = (varred_kl[idx] - true_kl) ** 2
        kl_sqerr["squared"][run] = (squared_kl[idx] - true_kl) ** 2

        cum_lq = np.cumsum(q * l[:, None], axis=0)
        cum_q = np.cumsum(q, axis=0)
        cum_bad_q = np.cumsum(q * bad_terms[:, None], axis=0)

        vanilla_grad = cum_lq / ns_full[:, None]
        vanilla_bad = cum_q / ns_full[:, None]
        vr_bad = cum_bad_q / ns_full[:, None]

        err_vanilla = vanilla_grad - true_grad[None, :]
        err_bad = vanilla_bad - true_grad[None, :]
        err_vr_bad = vr_bad - true_grad[None, :]

        grad_rmse["vanilla"][run] = np.sqrt(np.sum(err_vanilla[idx] ** 2, axis=1))
        grad_rmse["vanilla_incorrect"][run] = np.sqrt(np.sum(err_bad[idx] ** 2, axis=1))
        grad_rmse["vr_incorrect"][run] = np.sqrt(np.sum(err_vr_bad[idx] ** 2, axis=1))

        # Leave-one-out baseline for KL gradient (valid for n >= 2)
        nvals = n_values.copy()
        valid = nvals >= 2
        if np.any(valid):
            n_valid = nvals[valid]
            loo = np.zeros((n_valid.shape[0], k), dtype=np.float64)
            for j, n in enumerate(n_valid):
                l_n = l[:n]
                q_n = q[:n]
                baseline = (np.sum(l_n) - l_n) / (n - 1)
                loo[j] = np.mean((l_n - baseline)[:, None] * q_n, axis=0)
            err_loo = loo - true_grad[None, :]
            grad_rmse["vanilla_loo"][run, valid] = np.sqrt(np.sum(err_loo**2, axis=1))

    kl_curves = {name: mean_sem(values) for name, values in kl_sqerr.items()}
    grad_curves = {name: mean_sem(values) for name, values in grad_rmse.items()}
    return n_values, kl_curves, grad_curves


def run_fig3(
    num_runs: int,
    steps: int,
    k: int,
    n: int,
    eta: float,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, Curve]]:
    methods = ["analytic", "vanilla", "vanilla_loo", "vanilla_incorrect", "vr_incorrect"]
    traj = {m: np.zeros((num_runs, steps + 1), dtype=np.float64) for m in methods}

    for run in range(num_runs):
        rng_init = np.random.default_rng(seed + 10_000 + run)
        eps1 = rng_init.normal(size=k)
        eps2 = rng_init.normal(size=k)
        pref = softmax(eps1)
        theta0 = eps1 + eps2

        init_kl, _ = kl_pi_ref(softmax(theta0), pref)
        init_kl = max(init_kl, 1e-12)

        for midx, method in enumerate(methods):
            theta = theta0.copy()
            rng = np.random.default_rng(seed + 20_000 + run * 31 + midx)

            for t in range(steps + 1):
                pi = softmax(theta)
                kl_val, log_ratio = kl_pi_ref(pi, pref)
                traj[method][run, t] = kl_val / init_kl

                if t == steps:
                    break

                if method == "analytic":
                    grad = kl_grad_exact(pi, log_ratio)
                else:
                    grad = kl_grad_sample(pi, pref, log_ratio, n=n, method=method, rng=rng)

                theta -= eta * grad

    curves = {m: mean_sem(moving_average_rows(v, window=11)) for m, v in traj.items()}
    return np.arange(steps + 1), curves


def reward_grad_sample_with_loo(
    pi: np.ndarray,
    reward_vec: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    actions, _, q = choose_actions(pi, n, rng)
    rewards = reward_vec[actions]
    if n <= 1:
        centered = rewards
    else:
        baseline = (np.sum(rewards) - rewards) / (n - 1)
        centered = rewards - baseline
    return np.mean(centered[:, None] * q, axis=0)


def run_reward_experiment(
    num_runs: int,
    steps: int,
    k: int,
    n: int,
    beta: float,
    eta: float,
    methods: List[str],
    seed: int,
    normalize_by_init_kl: bool = False,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    traj = {m: np.zeros((num_runs, steps + 1), dtype=np.float64) for m in methods}

    for run in range(num_runs):
        rng_init = np.random.default_rng(seed + 30_000 + run)

        eps1 = rng_init.normal(size=k)
        pref = softmax(eps1)
        reward_vec = rng_init.normal(size=k)

        # Figure 4 setup: initialize pi = pi_ref.
        theta0 = eps1.copy()

        logit_star = log_probs(pref) + (reward_vec / beta)
        pi_star = softmax(logit_star)
        init_kl_to_star, _ = kl_pi_ref(pref, pi_star)
        init_kl_to_star = max(init_kl_to_star, 1e-12)

        for midx, method in enumerate(methods):
            theta = theta0.copy()
            rng = np.random.default_rng(seed + 40_000 + run * 41 + midx)

            for t in range(steps + 1):
                pi = softmax(theta)
                kl_to_star, _ = kl_pi_ref(pi, pi_star)
                if normalize_by_init_kl:
                    traj[method][run, t] = kl_to_star / init_kl_to_star
                else:
                    traj[method][run, t] = kl_to_star

                if t == steps:
                    break

                _, log_ratio_ref = kl_pi_ref(pi, pref)
                grad_kl_exact = kl_grad_exact(pi, log_ratio_ref)

                if method == "analytic":
                    grad_reward = reward_grad_exact(pi, reward_vec)
                    grad = grad_reward - beta * grad_kl_exact
                else:
                    grad_reward = reward_grad_sample_with_loo(pi, reward_vec, n=n, rng=rng)
                    grad_kl = kl_grad_sample(pi, pref, log_ratio_ref, n=n, method=method, rng=rng)
                    grad = grad_reward - beta * grad_kl

                theta += eta * grad

    return np.arange(steps + 1), traj


def style_axis(ax: plt.Axes) -> None:
    ax.grid(alpha=0.25, which="both")


def plot_with_ci(
    ax: plt.Axes,
    x: np.ndarray,
    curve: Curve,
    method: str,
    marker: str = "o",
    linewidth: float = 2.0,
) -> None:
    y = curve.mean
    s = curve.sem
    lower = np.clip(y - s, 1e-12, None)
    upper = np.clip(y + s, 1e-12, None)
    ax.plot(
        x,
        y,
        marker=marker,
        linewidth=linewidth,
        markersize=5,
        color=METHOD_COLORS[method],
        label=METHOD_LABELS[method],
    )
    ax.fill_between(x, lower, upper, color=METHOD_COLORS[method], alpha=0.18)


def save_figure_1(output_dir: Path, ns: np.ndarray, curves: Dict[str, Curve]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for m in ["vanilla", "varred", "squared"]:
        plot_with_ci(ax, ns, curves[m], m)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Sample size")
    ax.set_ylabel("Mean squared error")
    ax.set_title("KL estimation")
    ax.set_xticks(ns)
    ax.set_xticklabels([rf"$2^{{{int(np.log2(v))}}}$" for v in ns])
    style_axis(ax)
    ax.legend(frameon=True, loc="upper right")
    fig.tight_layout()
    fig.savefig(output_dir / "figure_1.png", dpi=240)
    plt.close(fig)


def save_figure_2(output_dir: Path, ns: np.ndarray, curves: Dict[str, Curve]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for m in ["vanilla", "vanilla_loo", "vanilla_incorrect", "vr_incorrect"]:
        c = curves[m]
        valid = ~np.isnan(c.mean)
        plot_with_ci(ax, ns[valid], Curve(c.mean[valid], c.sem[valid]), m)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Sample size")
    ax.set_ylabel("Root mean squared error")
    ax.set_title("KL gradient estimation")
    ax.set_xticks(ns)
    ax.set_xticklabels([rf"$2^{{{int(np.log2(v))}}}$" for v in ns])
    style_axis(ax)
    ax.legend(frameon=True, loc="lower left")
    fig.tight_layout()
    fig.savefig(output_dir / "figure_2.png", dpi=240)
    plt.close(fig)


def save_figure_3(output_dir: Path, x: np.ndarray, curves: Dict[str, Curve]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for m in ["analytic", "vanilla", "vanilla_loo", "vanilla_incorrect", "vr_incorrect"]:
        c = curves[m]
        lower = np.clip(c.mean - c.sem, 1e-10, None)
        upper = np.clip(c.mean + c.sem, 1e-10, None)
        ax.plot(x, c.mean, color=METHOD_COLORS[m], label=METHOD_LABELS[m], linewidth=2)
        ax.fill_between(x, lower, upper, color=METHOD_COLORS[m], alpha=0.16)
    ax.set_yscale("log")
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Normalized KL")
    ax.set_title("Minimizing KL")
    style_axis(ax)
    ax.legend(frameon=True, loc="center right")
    fig.tight_layout()
    fig.savefig(output_dir / "figure_3.png", dpi=240)
    plt.close(fig)


def save_figure_4(output_dir: Path, x: np.ndarray, curves: Dict[str, Curve]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for m in ["analytic", "vanilla", "vanilla_loo", "vanilla_incorrect", "vr_incorrect"]:
        c = curves[m]
        lower = np.clip(c.mean - c.sem, 1e-10, None)
        upper = np.clip(c.mean + c.sem, 1e-10, None)
        ax.plot(x, c.mean, color=METHOD_COLORS[m], label=METHOD_LABELS[m], linewidth=2)
        ax.fill_between(x, lower, upper, color=METHOD_COLORS[m], alpha=0.16)
    ax.set_yscale("log")
    ax.set_xlabel("Training steps")
    ax.set_ylabel(r"Normalized KL against $\pi^*$")
    ax.set_title("KL-regularized reward maximization")
    style_axis(ax)
    ax.legend(frameon=True, loc="lower left")
    fig.tight_layout()
    fig.savefig(output_dir / "figure_4.png", dpi=240)
    plt.close(fig)


def save_figure_5(output_dir: Path, n_values: np.ndarray, curves: Dict[str, Curve]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for m in ["vanilla", "vanilla_loo", "vr_incorrect"]:
        plot_with_ci(ax, n_values, curves[m], m)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(n_values)
    ax.set_xticklabels([str(int(v)) for v in n_values])
    ax.set_xlabel("Sample size")
    ax.set_ylabel(r"Converged KL against $\pi^*$")
    ax.set_title("KL-regularized reward maximization")
    style_axis(ax)
    ax.legend(frameon=True, loc="upper right")
    fig.tight_layout()
    fig.savefig(output_dir / "figure_5.png", dpi=240)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reproduce tabular Figures 1-5 from arXiv:2506.09477")
    p.add_argument("--num-runs", type=int, default=100, help="Independent runs (paper uses 100).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", type=Path, default=Path("figures"))
    p.add_argument("--fig3-steps", type=int, default=1000)
    p.add_argument("--fig4-steps", type=int, default=250)
    p.add_argument("--k", type=int, default=100, help="Number of arms |Y| (paper uses 100).")
    p.add_argument("--beta", type=float, default=1.0, help="KL regularization coefficient for Figures 4-5.")
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running with num_runs={args.num_runs}, seed={args.seed}, k={args.k}, beta={args.beta}")

    t0 = time.time()
    n_values = (2 ** np.arange(0, 11)).astype(int)  # 1..1024

    print("[1/5] Figures 1-2 ...")
    ns, fig1_curves, fig2_curves = run_fig12(
        num_runs=args.num_runs,
        n_values=n_values,
        k=args.k,
        seed=args.seed,
    )
    save_figure_1(args.output_dir, ns, fig1_curves)
    save_figure_2(args.output_dir, ns, fig2_curves)
    print(f"      done in {time.time() - t0:.1f}s")

    t1 = time.time()
    print("[2/5] Figure 3 ...")
    x3, traj3 = run_fig3(
        num_runs=args.num_runs,
        steps=args.fig3_steps,
        k=args.k,
        n=4,
        eta=1.0,
        seed=args.seed,
    )
    save_figure_3(args.output_dir, x3, traj3)
    print(f"      done in {time.time() - t1:.1f}s")

    t2 = time.time()
    print("[3/5] Figure 4 ...")
    methods4 = ["analytic", "vanilla", "vanilla_loo", "vanilla_incorrect", "vr_incorrect"]
    x4, raw4 = run_reward_experiment(
        num_runs=args.num_runs,
        steps=args.fig4_steps,
        k=args.k,
        n=4,
        beta=args.beta,
        eta=1.0,
        methods=methods4,
        seed=args.seed,
        normalize_by_init_kl=True,
    )
    fig4_curves = {m: mean_sem(moving_average_rows(raw4[m], window=11)) for m in methods4}
    save_figure_4(args.output_dir, x4, fig4_curves)
    print(f"      done in {time.time() - t2:.1f}s")

    t3 = time.time()
    print("[4/5] Figure 5 ...")
    n_ablate = np.array([4, 16, 64], dtype=int)
    methods5 = ["vanilla", "vanilla_loo", "vr_incorrect"]
    stats = {m: np.zeros((args.num_runs, len(n_ablate)), dtype=np.float64) for m in methods5}

    for i, n in enumerate(n_ablate):
        _, raw = run_reward_experiment(
            num_runs=args.num_runs,
            steps=args.fig4_steps,
            k=args.k,
            n=int(n),
            beta=args.beta,
            eta=1.0,
            methods=methods5,
            seed=args.seed + 1000 * (i + 1),
            normalize_by_init_kl=False,
        )
        for m in methods5:
            stats[m][:, i] = np.mean(raw[m][:, -20:], axis=1)

    fig5_curves = {m: mean_sem(v) for m, v in stats.items()}
    save_figure_5(args.output_dir, n_ablate, fig5_curves)
    print(f"      done in {time.time() - t3:.1f}s")

    total = time.time() - t0
    print(f"Finished in {total:.1f}s")
    print(f"Saved figures to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
