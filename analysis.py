"""
Analysis & Visualization Module
================================

Fan charts, sensitivity analysis (Sobol indices), and summary plots for
the Monte Carlo AI-Economy simulation.

Sobol analysis is parallelized via multiprocessing for significant speedup.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

from simulation import SimulationConfig, SimulationResults, run_simulation


# ──────────────────────────────────────────────────────────────────────────────
# Fan Charts
# ──────────────────────────────────────────────────────────────────────────────

def _make_period_labels(n):
    return [f"{i * 6}mo" for i in range(n)]


def plot_fan_charts(results: SimulationResults, out_dir: str = "plots") -> None:
    """
    Generate fan charts (median + 5/25/75/95 percentile bands) for all
    state variables and save to *out_dir*.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    variables = [
        ("AI_Capability",       results.C,   "AI Capability Index ($C_t$)"),
        ("Adoption_Rate",       results.A,   "Adoption Rate ($A_t$)"),
        ("Labor_Displacement",  results.L,   "Labor Displacement ($L_t$)"),
        ("Unemployment",        results.U,   "Unemployment ($U_t$)"),
        ("Redistribution",      results.R,   "Redistribution Intensity ($R_t$)"),
        ("Profit_Share",        results.pi,  "Corporate Profit Share ($\\pi_t$)"),
        ("GDP",                 results.GDP, "GDP (indexed)"),
        ("Consumer_Income",     results.Y,   "Consumer Income ($Y_t$)"),
        ("GDP_Growth",          results.g,   "GDP Growth ($g_t$)"),
        ("Wellbeing",           results.W,   "Mental Wellbeing ($W_t$)"),
    ]

    for fname, data, title in variables:
        _draw_fan(data, title, f"{out_dir}/{fname}.png")

    print(f"  ✓ Fan charts saved to {out_dir}/")


def _draw_fan(data: np.ndarray, title: str, path: str) -> None:
    """Draw a single fan chart and save."""
    T = data.shape[1]
    x = np.arange(T)
    labels = _make_period_labels(T)

    p5  = np.percentile(data, 5, axis=0)
    p25 = np.percentile(data, 25, axis=0)
    p50 = np.median(data, axis=0)
    p75 = np.percentile(data, 75, axis=0)
    p95 = np.percentile(data, 95, axis=0)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(x, p5, p95, alpha=0.15, color="steelblue", label="5–95 %ile")
    ax.fill_between(x, p25, p75, alpha=0.35, color="steelblue", label="25–75 %ile")
    ax.plot(x, p50, color="steelblue", linewidth=2, label="Median")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Period (6-month increments)")
    ax.set_ylabel("Value")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# Terminal distribution histograms
# ──────────────────────────────────────────────────────────────────────────────

def plot_terminal_distributions(results: SimulationResults,
                                out_dir: str = "plots") -> None:
    """Histograms of key terminal-period values."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    panels = [
        ("Consumer Share",    results.Y[:, -1] / (results.GDP[:, -1] + 1e-12)),
        ("Unemployment (T)",  results.U[:, -1]),
        ("Profit Share (T)",  results.pi[:, -1]),
        ("Wellbeing (T)",     results.W[:, -1]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (label, vals) in zip(axes.ravel(), panels):
        ax.hist(vals, bins=60, color="steelblue", alpha=0.7, edgecolor="white")
        ax.axvline(np.median(vals), color="red", ls="--", lw=1.2, label="Median")
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    fig.suptitle("Terminal-Period Distributions (t = T)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(f"{out_dir}/terminal_distributions.png", dpi=150)
    plt.close(fig)
    print(f"  ✓ Terminal distributions saved to {out_dir}/terminal_distributions.png")


# ──────────────────────────────────────────────────────────────────────────────
# Self-contained Sobol Sensitivity Analysis (parallelized)
# ──────────────────────────────────────────────────────────────────────────────

def _saltelli_sample(bounds: list, n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate Saltelli sampling matrix for Sobol analysis.

    Creates N × (2D + 2) parameter combinations from two independent
    quasi-random base matrices A and B, producing the cross-matrices
    AB_i needed for Sobol index estimation.

    Returns
    -------
    samples : ndarray of shape (N*(2D+2), D)
    """
    D = len(bounds)
    bounds = np.array(bounds)
    lo, hi = bounds[:, 0], bounds[:, 1]

    # Two independent base matrices in [0,1]^D → scaled to bounds
    A = rng.random((n, D)) * (hi - lo) + lo
    B = rng.random((n, D)) * (hi - lo) + lo

    # Build Saltelli sample: A, B, then D cross-matrices AB_i
    samples = [A, B]
    for i in range(D):
        AB_i = B.copy()
        AB_i[:, i] = A[:, i]
        samples.append(AB_i)
    # Also add BA_i for total-order estimation
    for i in range(D):
        BA_i = A.copy()
        BA_i[:, i] = B[:, i]
        samples.append(BA_i)

    return np.vstack(samples)


def _sobol_analyze(Y: np.ndarray, n: int, D: int) -> dict:
    """
    Compute first-order (S1) and total-order (ST) Sobol indices
    from Saltelli-structured model output using the Jansen estimator.

    Parameters
    ----------
    Y : ndarray of shape (N*(2D+2),)
        Model outputs corresponding to the Saltelli sample.
    n : int
        Base sample size N.
    D : int
        Number of parameters.

    Returns
    -------
    dict with 'S1' and 'ST' arrays of shape (D,).
    """
    Y_A = Y[:n]
    Y_B = Y[n:2 * n]
    f0_sq = np.mean(Y_A) * np.mean(Y_B)
    var_total = np.var(np.concatenate([Y_A, Y_B]))

    S1 = np.zeros(D)
    ST = np.zeros(D)

    for i in range(D):
        Y_AB_i = Y[2 * n + i * n: 2 * n + (i + 1) * n]
        Y_BA_i = Y[2 * n + D * n + i * n: 2 * n + D * n + (i + 1) * n]

        # First-order (Saltelli 2010, eq. b)
        S1[i] = np.mean(Y_B * (Y_AB_i - Y_A)) / (var_total + 1e-15)

        # Total-order (Jansen 1999)
        ST[i] = np.mean((Y_A - Y_BA_i) ** 2) / (2.0 * var_total + 1e-15)

    return {"S1": S1, "ST": ST}


def _run_single_sobol_simulation(args):
    """
    Worker function for parallel Sobol evaluation.
    Each call runs a single simulation with specific parameters.
    """
    i, param_row, base_seed, base_n_paths = args
    cfg = SimulationConfig(
        n_paths=max(500, base_n_paths // 20),
        seed=base_seed + i,
        mu_C=float(param_row[0]),
        sigma_C=float(param_row[1]),
        friction=float(param_row[2]),
        elasticity=float(param_row[3]),
        realloc_rate=float(param_row[4]),
        U_threshold=float(param_row[5]),
    )
    res = run_simulation(cfg)
    return i, res.gini_proxy, res.demand_collapse_prob, res.debt_gdp_stress_prob


def run_sobol_analysis(base_config: Optional[SimulationConfig] = None,
                       n_sobol: int = 64,
                       out_dir: str = "plots",
                       max_workers: Optional[int] = None) -> dict:
    """
    Sobol sensitivity analysis over 6 key parameters.

    Uses a self-contained Saltelli sampling + Jansen estimator to compute
    first-order (S1) and total-order (ST) Sobol indices for three metrics:
      - Gini Proxy
      - Demand Collapse Probability
      - Debt/GDP Stress Probability

    Simulations are run in parallel using ProcessPoolExecutor for speed.

    Parameters
    ----------
    base_config : SimulationConfig, optional
        Baseline config (only seed & n_paths used as defaults).
    n_sobol : int
        Saltelli N parameter (total evals = N × (2D + 2)).
    out_dir : str
        Directory for output plots.
    max_workers : int, optional
        Max parallel workers. Defaults to CPU count.

    Returns
    -------
    dict with keys 'gini', 'demand_collapse', 'debt_stress', each
    containing dicts with 'S1' and 'ST' arrays.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    if base_config is None:
        base_config = SimulationConfig()

    param_names = [
        "mu_C",           # AI doubling-time mean
        "sigma_C",        # AI growth volatility
        "friction",       # Regulatory friction
        "elasticity",     # Policy response elasticity
        "realloc_rate",   # Labor reallocation speed
        "U_threshold",    # Unemployment policy trigger
    ]
    bounds = [
        [0.50, 0.90],     # mu_C
        [0.05, 0.25],     # sigma_C
        [0.05, 0.30],     # friction
        [0.20, 0.80],     # elasticity
        [0.10, 0.35],     # realloc_rate
        [0.06, 0.15],     # U_threshold
    ]
    D = len(param_names)

    rng = np.random.default_rng(base_config.seed + 999)
    param_samples = _saltelli_sample(bounds, n_sobol, rng)
    n_evals = param_samples.shape[0]
    print(f"  Sobol: {n_evals} parameter combinations to evaluate …")

    # Storage for output metrics
    Y_gini = np.zeros(n_evals)
    Y_demand = np.zeros(n_evals)
    Y_debt = np.zeros(n_evals)

    # Build work items
    work_items = [
        (i, param_samples[i], base_config.seed, base_config.n_paths)
        for i in range(n_evals)
    ]

    # Run simulations in parallel
    if max_workers is None:
        max_workers = min(multiprocessing.cpu_count(), 8)

    completed = 0
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_run_single_sobol_simulation, item): item[0]
                   for item in work_items}

        for future in as_completed(futures):
            i, gini, demand, debt = future.result()
            Y_gini[i] = gini
            Y_demand[i] = demand
            Y_debt[i] = debt
            completed += 1
            if completed % 100 == 0 or completed == n_evals:
                print(f"    [{completed}/{n_evals}]")

    # Analyze
    analysis = {}
    metrics = [
        ("gini",            Y_gini,   "Gini Proxy"),
        ("demand_collapse", Y_demand, "Demand Collapse Prob"),
        ("debt_stress",     Y_debt,   "Debt/GDP Stress Prob"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (key, Y_vals, label) in zip(axes, metrics):
        si = _sobol_analyze(Y_vals, n_sobol, D)
        analysis[key] = si

        x_pos = np.arange(D)
        width = 0.35
        ax.bar(x_pos - width / 2, si["S1"], width, label="S1 (first-order)",
               color="steelblue", alpha=0.8)
        ax.bar(x_pos + width / 2, si["ST"], width, label="ST (total-order)",
               color="coral", alpha=0.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(param_names, rotation=35, ha="right", fontsize=8)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel("Sobol Index")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.2)

    fig.suptitle("Sobol Sensitivity Indices", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(f"{out_dir}/sobol_sensitivity.png", dpi=150)
    plt.close(fig)
    print(f"  ✓ Sobol sensitivity plot saved to {out_dir}/sobol_sensitivity.png")

    return analysis
