"""
Monte Carlo AI-Economy Co-Evolution Simulation Engine
=====================================================

Vectorized stochastic simulation modeling the co-evolution of AI capability,
labor markets, and governance over a 5-year (10-period) horizon.

All paths are computed simultaneously via NumPy broadcasting — zero Python
loops over the path dimension.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SimulationConfig:
    """All tunable parameters with documented defaults."""

    # Simulation structure
    n_paths: int = 10_000
    n_periods: int = 10          # 10 × 6-month periods = 5 years
    seed: int = 42

    # ── AI Capability ────────────────────────────────────────────────────
    C0: float = 1.0              # Initial capability index (normalised)
    mu_C: float = 0.693          # ln(2) ≈ 6-month doubling mean
    sigma_C: float = 0.15        # Log-growth volatility

    # ── Adoption (Bass diffusion) ────────────────────────────────────────
    A0: float = 0.05             # Initial adoption fraction
    p_innov: float = 0.01        # Innovation (external) coefficient
    q_imit_base: float = 0.30    # Base imitation coefficient
    q_cap_scale_max: float = 5.0 # Cap on capability multiplier for q
    friction: float = 0.15       # Regulatory friction coefficient

    # ── Labor Displacement ───────────────────────────────────────────────
    alpha_L: float = 0.3         # Elasticity to log-capability
    beta_L: float = 0.5          # Elasticity to adoption
    gamma_L: float = 3.0         # Displacement threshold shift
    beta_noise_a: float = 2.0    # Beta noise shape α
    beta_noise_b: float = 5.0    # Beta noise shape β

    # ── Unemployment ─────────────────────────────────────────────────────
    U_base: float = 0.04         # Structural unemployment floor
    realloc_rate: float = 0.20   # Labor reallocation speed

    # ── Policy / Redistribution ──────────────────────────────────────────
    R0: float = 0.15             # Initial redistribution (% GDP)
    R_max: float = 0.60          # Upper bound on redistribution
    U_threshold: float = 0.10    # Unemployment trigger for policy
    elasticity: float = 0.50     # Policy response elasticity
    R_decay: float = 0.95        # Decay when below threshold

    # ── Profit Share ─────────────────────────────────────────────────────
    pi_base: float = 0.30        # Baseline corporate profit share
    delta_pi: float = 0.15       # Profit uplift from productivity
    lambda_pi: float = 0.20      # Profit drag from redistribution
    sigma_pi: float = 0.02       # Profit share shock σ
    kappa: float = 0.10          # Productivity gain coefficient

    # ── GDP ───────────────────────────────────────────────────────────────
    GDP0: float = 1.0            # Normalised initial GDP
    g_base: float = 0.01         # Baseline per-period growth
    psi_g: float = 0.10          # GDP uplift from productivity
    omega_g: float = 0.30        # GDP drag from excess unemployment
    sigma_g: float = 0.01        # GDP growth shock σ

    # ── Wellbeing ─────────────────────────────────────────────────────────
    wb_weight_U: float = 0.40    # Weight on unemployment level
    wb_weight_cv: float = 0.30   # Weight on income volatility
    wb_weight_dU: float = 0.30   # Weight on unemployment change
    wb_cv_window: int = 3        # Rolling window for income CV


# ──────────────────────────────────────────────────────────────────────────────
# Results container
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SimulationResults:
    """Stores all path-level time series and terminal metrics."""

    # State trajectories — shape: (n_paths, n_periods + 1)
    C: np.ndarray = field(default_factory=lambda: np.empty(0))
    A: np.ndarray = field(default_factory=lambda: np.empty(0))
    L: np.ndarray = field(default_factory=lambda: np.empty(0))
    U: np.ndarray = field(default_factory=lambda: np.empty(0))
    R: np.ndarray = field(default_factory=lambda: np.empty(0))
    pi: np.ndarray = field(default_factory=lambda: np.empty(0))
    GDP: np.ndarray = field(default_factory=lambda: np.empty(0))
    Y: np.ndarray = field(default_factory=lambda: np.empty(0))
    g: np.ndarray = field(default_factory=lambda: np.empty(0))
    W: np.ndarray = field(default_factory=lambda: np.empty(0))

    # Terminal metrics — shape: (n_paths,)
    gini_proxy: np.ndarray = field(default_factory=lambda: np.empty(0))
    demand_collapse_prob: float = 0.0
    debt_gdp_stress_prob: float = 0.0

    config: Optional[SimulationConfig] = None


# ──────────────────────────────────────────────────────────────────────────────
# Sigmoid utility
# ──────────────────────────────────────────────────────────────────────────────

def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid — clips to prevent overflow warnings."""
    x = np.clip(x, -500, 500)
    return np.where(x >= 0,
                    1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))


# ──────────────────────────────────────────────────────────────────────────────
# Core simulation
# ──────────────────────────────────────────────────────────────────────────────

def run_simulation(config: Optional[SimulationConfig] = None) -> SimulationResults:
    """
    Run the full Monte Carlo simulation.

    Parameters
    ----------
    config : SimulationConfig, optional
        If None, uses defaults.

    Returns
    -------
    SimulationResults
        All trajectories and terminal metrics.
    """
    if config is None:
        config = SimulationConfig()

    N = config.n_paths
    T = config.n_periods
    cfg = config

    # ── RNG setup ────────────────────────────────────────────────────────
    ss = np.random.SeedSequence(cfg.seed)
    rng = np.random.default_rng(ss)

    # ── Allocate state arrays  (N paths × T+1 periods) ───────────────────
    C  = np.zeros((N, T + 1))
    A  = np.zeros((N, T + 1))
    L  = np.zeros((N, T + 1))
    U  = np.zeros((N, T + 1))
    R  = np.zeros((N, T + 1))
    pi = np.zeros((N, T + 1))
    GDP = np.zeros((N, T + 1))
    Y  = np.zeros((N, T + 1))
    g  = np.zeros((N, T + 1))
    W  = np.zeros((N, T + 1))

    # ── Initial conditions ───────────────────────────────────────────────
    C[:, 0]   = cfg.C0
    A[:, 0]   = cfg.A0
    R[:, 0]   = cfg.R0
    pi[:, 0]  = cfg.pi_base
    GDP[:, 0] = cfg.GDP0

    # Compute derived t=0 values
    L[:, 0] = _sigmoid(cfg.alpha_L * np.log(C[:, 0] + 1e-12)
                        + cfg.beta_L * A[:, 0] - cfg.gamma_L)
    U[:, 0] = np.maximum(0.0, L[:, 0] - cfg.realloc_rate * A[:, 0]) + cfg.U_base
    wage_share_0 = 1.0 - pi[:, 0]
    Y[:, 0] = GDP[:, 0] * (wage_share_0 * (1.0 - U[:, 0]) + R[:, 0])
    W[:, 0] = 100.0 * (1.0 - cfg.wb_weight_U * U[:, 0])

    # ── Pre-draw ALL random variates (vectorised) ────────────────────────
    eps_C  = rng.standard_normal((N, T))           # capability shocks
    eps_pi = rng.standard_normal((N, T))           # profit share shocks
    eps_g  = rng.standard_normal((N, T))           # GDP growth shocks
    eta_L  = rng.beta(cfg.beta_noise_a,
                      cfg.beta_noise_b, (N, T))    # displacement noise
    eta_L -= cfg.beta_noise_a / (cfg.beta_noise_a + cfg.beta_noise_b)  # zero-mean
    eps_R  = rng.beta(2.0, 2.0, (N, T))           # policy response noise

    # ── Main simulation loop (over periods, NOT paths) ───────────────────
    for t in range(T):
        # 1. AI Capability — lognormal growth
        C[:, t + 1] = C[:, t] * np.exp(cfg.mu_C + cfg.sigma_C * eps_C[:, t])

        # 2. Adoption — Bass diffusion with regulatory friction
        q_imit = cfg.q_imit_base * np.minimum(C[:, t] / cfg.C0, cfg.q_cap_scale_max)
        dA = (cfg.p_innov * (1.0 - A[:, t])
              + q_imit * A[:, t] * (1.0 - A[:, t])
              - cfg.friction * R[:, t] * (1.0 - A[:, t]))
        A[:, t + 1] = np.clip(A[:, t] + dA, 0.0, 1.0)

        # 3. Labor Displacement — sigmoid + zero-mean Beta noise
        raw_L = _sigmoid(cfg.alpha_L * np.log(C[:, t + 1] + 1e-12)
                         + cfg.beta_L * A[:, t + 1] - cfg.gamma_L)
        L[:, t + 1] = np.clip(raw_L + eta_L[:, t], 0.0, 1.0)

        # 4. Unemployment — displacement minus reallocation
        U[:, t + 1] = np.maximum(
            0.0,
            L[:, t + 1] - cfg.realloc_rate * A[:, t + 1]
        ) + cfg.U_base

        # 5. Endogenous Policy Response
        above = U[:, t + 1] > cfg.U_threshold
        delta_R = cfg.elasticity * (U[:, t + 1] - cfg.U_threshold) * eps_R[:, t]
        R_new = np.where(above,
                         R[:, t] + delta_R,
                         R[:, t] * cfg.R_decay)
        R[:, t + 1] = np.clip(R_new, 0.0, cfg.R_max)

        # 6. Productivity gain & Profit Share
        prod_gain = cfg.kappa * A[:, t + 1] * np.log(1.0 + C[:, t + 1])
        pi[:, t + 1] = np.clip(
            cfg.pi_base + cfg.delta_pi * prod_gain
            - cfg.lambda_pi * R[:, t + 1]
            + cfg.sigma_pi * eps_pi[:, t],
            0.0, 1.0
        )

        # 7. GDP Growth
        g[:, t + 1] = (cfg.g_base
                       + cfg.psi_g * prod_gain
                       - cfg.omega_g * np.maximum(0.0, U[:, t + 1] - 0.08)
                       + cfg.sigma_g * eps_g[:, t])

        # 8. Consumer Income (demand feedback)
        wage_share = 1.0 - pi[:, t + 1]
        Y[:, t + 1] = GDP[:, t] * (1.0 + g[:, t + 1]) * (
            wage_share * (1.0 - U[:, t + 1]) + R[:, t + 1]
        )

        # 9. GDP with demand feedback
        demand_ratio = np.clip(Y[:, t + 1] / (GDP[:, t] * (1.0 + g[:, t + 1]) + 1e-12),
                               0.0, 2.0)
        GDP[:, t + 1] = GDP[:, t] * (1.0 + g[:, t + 1]) * (0.5 + 0.5 * demand_ratio)

        # 10. Mental Wellbeing Proxy
        # Rolling CV of income (use available history)
        start = max(0, t + 2 - cfg.wb_cv_window)
        Y_window = Y[:, start:t + 2]
        y_mean = np.mean(Y_window, axis=1)
        y_std = np.std(Y_window, axis=1)
        income_cv = np.where(y_mean > 1e-12, y_std / y_mean, 0.0)

        dU = np.maximum(0.0, U[:, t + 1] - U[:, t])
        W[:, t + 1] = 100.0 * (1.0
                                - cfg.wb_weight_U * U[:, t + 1]
                                - cfg.wb_weight_cv * income_cv
                                - cfg.wb_weight_dU * dU)

    # ── Terminal Metrics ─────────────────────────────────────────────────
    consumer_share_T = Y[:, -1] / (GDP[:, -1] + 1e-12)

    # Gini proxy: Gini coefficient of the terminal consumer shares
    gini_proxy = _compute_gini(consumer_share_T)

    # Demand collapse: share of paths where consumer share < 0.5
    demand_collapse_prob = float(np.mean(consumer_share_T < 0.5))

    # Debt-to-GDP stress: cumulative redistribution vs cumulative GDP
    cumulative_R = np.sum(R[:, 1:] * GDP[:, 1:], axis=1)   # R is share of GDP
    cumulative_GDP = np.sum(GDP[:, 1:], axis=1)
    debt_gdp_stress_prob = float(np.mean(cumulative_R > 0.4 * cumulative_GDP))

    return SimulationResults(
        C=C, A=A, L=L, U=U, R=R, pi=pi, GDP=GDP, Y=Y, g=g, W=W,
        gini_proxy=gini_proxy,
        demand_collapse_prob=demand_collapse_prob,
        debt_gdp_stress_prob=debt_gdp_stress_prob,
        config=config,
    )


def _compute_gini(values: np.ndarray) -> np.ndarray:
    """
    Compute the Gini coefficient of a 1-D array.

    Uses the mean-absolute-difference formula:
        G = Σᵢ Σⱼ |xᵢ - xⱼ| / (2 n² x̄)

    For computational efficiency with large N, we use the sorted-values
    shortcut: G = (2 Σᵢ i·x_(i)) / (n Σᵢ x_(i)) − (n+1)/n
    """
    x = np.sort(values)
    n = len(x)
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * x)) / (n * np.sum(x) + 1e-12) - (n + 1.0) / n)


def print_summary(results: SimulationResults) -> None:
    """Print human-readable summary statistics."""
    T = results.config.n_periods
    N = results.config.n_paths

    print("=" * 70)
    print(f"  Monte Carlo AI-Economy Simulation — {N:,} paths × {T} periods")
    print("=" * 70)

    def _stats(name, arr):
        vals = arr[:, -1]
        print(f"  {name:30s}  "
              f"median={np.median(vals):.4f}  "
              f"mean={np.mean(vals):.4f}  "
              f"p5={np.percentile(vals, 5):.4f}  "
              f"p95={np.percentile(vals, 95):.4f}")

    print("\n── Terminal-Period State Variables (t = T) ──")
    _stats("AI Capability (C_T)", results.C)
    _stats("Adoption Rate (A_T)", results.A)
    _stats("Labor Displacement (L_T)", results.L)
    _stats("Unemployment (U_T)", results.U)
    _stats("Redistribution (R_T)", results.R)
    _stats("Profit Share (π_T)", results.pi)
    _stats("GDP (indexed)", results.GDP)
    _stats("Consumer Income (Y_T)", results.Y)
    _stats("GDP Growth (g_T)", results.g)
    _stats("Wellbeing (W_T)", results.W)

    print("\n── Aggregate Risk Metrics ──")
    print(f"  {'Gini Proxy':30s}  {results.gini_proxy:.4f}")
    print(f"  {'Demand Collapse Prob':30s}  {results.demand_collapse_prob:.4f}")
    print(f"  {'Debt/GDP Stress Prob':30s}  {results.debt_gdp_stress_prob:.4f}")
    print("=" * 70)
