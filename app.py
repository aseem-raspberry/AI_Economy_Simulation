"""
Flask backend for the Monte Carlo AI-Economy Simulation.

Serves the frontend and provides API endpoints for running simulations
with custom parameters and returning results + plots as JSON.
"""

import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, jsonify
from simulation import SimulationConfig, run_simulation

app = Flask(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the single-page frontend."""
    return render_template("index.html")


@app.route("/api/simulate", methods=["POST"])
def simulate():
    """
    Run simulation with user-provided parameters.

    Accepts JSON body with any subset of SimulationConfig fields.
    Returns summary statistics, risk metrics, and base64-encoded plots.
    """
    data = request.get_json(force=True, silent=True) or {}

    # Build config from defaults + overrides
    config = SimulationConfig(
        n_paths=min(int(data.get("n_paths", 10_000)), 50_000),
        n_periods=int(data.get("n_periods", 10)),
        seed=int(data.get("seed", 42)),
        mu_C=float(data.get("mu_C", 0.693)),
        sigma_C=float(data.get("sigma_C", 0.15)),
        A0=float(data.get("A0", 0.05)),
        p_innov=float(data.get("p_innov", 0.01)),
        q_imit_base=float(data.get("q_imit_base", 0.30)),
        friction=float(data.get("friction", 0.15)),
        alpha_L=float(data.get("alpha_L", 0.3)),
        beta_L=float(data.get("beta_L", 0.5)),
        gamma_L=float(data.get("gamma_L", 3.0)),
        U_base=float(data.get("U_base", 0.04)),
        realloc_rate=float(data.get("realloc_rate", 0.20)),
        R0=float(data.get("R0", 0.15)),
        R_max=float(data.get("R_max", 0.60)),
        U_threshold=float(data.get("U_threshold", 0.10)),
        elasticity=float(data.get("elasticity", 0.50)),
        R_decay=float(data.get("R_decay", 0.95)),
        pi_base=float(data.get("pi_base", 0.30)),
        delta_pi=float(data.get("delta_pi", 0.15)),
        lambda_pi=float(data.get("lambda_pi", 0.20)),
        sigma_pi=float(data.get("sigma_pi", 0.02)),
        kappa=float(data.get("kappa", 0.10)),
        g_base=float(data.get("g_base", 0.01)),
        psi_g=float(data.get("psi_g", 0.10)),
        omega_g=float(data.get("omega_g", 0.30)),
        sigma_g=float(data.get("sigma_g", 0.01)),
    )

    # Run simulation
    results = run_simulation(config)

    # Build summary statistics
    def _var_stats(arr):
        vals = arr[:, -1]
        return {
            "median": round(float(np.median(vals)), 4),
            "mean": round(float(np.mean(vals)), 4),
            "p5": round(float(np.percentile(vals, 5)), 4),
            "p95": round(float(np.percentile(vals, 95)), 4),
        }

    stats = {
        "AI Capability": _var_stats(results.C),
        "Adoption Rate": _var_stats(results.A),
        "Labor Displacement": _var_stats(results.L),
        "Unemployment": _var_stats(results.U),
        "Redistribution": _var_stats(results.R),
        "Profit Share": _var_stats(results.pi),
        "GDP": _var_stats(results.GDP),
        "Consumer Income": _var_stats(results.Y),
        "GDP Growth": _var_stats(results.g),
        "Wellbeing": _var_stats(results.W),
    }

    # Build time-series percentiles for interactive charts
    def _trajectory(arr):
        return {
            "p5": np.percentile(arr, 5, axis=0).tolist(),
            "p25": np.percentile(arr, 25, axis=0).tolist(),
            "median": np.median(arr, axis=0).tolist(),
            "p75": np.percentile(arr, 75, axis=0).tolist(),
            "p95": np.percentile(arr, 95, axis=0).tolist(),
        }

    trajectories = {
        "AI Capability": _trajectory(results.C),
        "Adoption Rate": _trajectory(results.A),
        "Labor Displacement": _trajectory(results.L),
        "Unemployment": _trajectory(results.U),
        "Redistribution": _trajectory(results.R),
        "Profit Share": _trajectory(results.pi),
        "GDP": _trajectory(results.GDP),
        "Consumer Income": _trajectory(results.Y),
        "GDP Growth": _trajectory(results.g),
        "Wellbeing": _trajectory(results.W),
    }

    # Generate plots as base64 PNGs
    plots = {}

    # Fan charts for key variables
    fan_vars = [
        ("ai_capability", results.C, "AI Capability Index ($C_t$)"),
        ("adoption", results.A, "Adoption Rate ($A_t$)"),
        ("unemployment", results.U, "Unemployment ($U_t$)"),
        ("redistribution", results.R, "Redistribution ($R_t$)"),
        ("gdp", results.GDP, "GDP (indexed)"),
        ("profit_share", results.pi, "Profit Share ($\\pi_t$)"),
        ("consumer_income", results.Y, "Consumer Income ($Y_t$)"),
        ("wellbeing", results.W, "Wellbeing ($W_t$)"),
        ("labor_displacement", results.L, "Labor Displacement ($L_t$)"),
        ("gdp_growth", results.g, "GDP Growth ($g_t$)"),
    ]

    for key, data_arr, title in fan_vars:
        plots[key] = _make_fan_chart_b64(data_arr, title)

    # Terminal distributions
    plots["terminal_dist"] = _make_terminal_dist_b64(results)

    return jsonify({
        "stats": stats,
        "metrics": {
            "gini_proxy": round(results.gini_proxy, 4),
            "demand_collapse_prob": round(results.demand_collapse_prob, 4),
            "debt_gdp_stress_prob": round(results.debt_gdp_stress_prob, 4),
        },
        "trajectories": trajectories,
        "plots": plots,
        "config": {
            "n_paths": config.n_paths,
            "n_periods": config.n_periods,
            "seed": config.seed,
        },
    })


# ──────────────────────────────────────────────────────────────────────────────
# Plot helpers (in-memory, base64)
# ──────────────────────────────────────────────────────────────────────────────

_PERIOD_LABELS = [f"{i * 6}mo" for i in range(11)]
_DARK_BG = "#0f1117"
_CARD_BG = "#1a1d26"
_TEXT_COLOR = "#e4e6eb"
_ACCENT = "#6c63ff"
_ACCENT2 = "#00d2ff"


def _style_ax(ax, title=""):
    """Apply dark theme to axis."""
    ax.set_facecolor(_CARD_BG)
    ax.set_title(title, fontsize=12, fontweight="bold", color=_TEXT_COLOR, pad=10)
    ax.tick_params(colors=_TEXT_COLOR, labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#333")
    ax.spines["left"].set_color("#333")
    ax.grid(True, alpha=0.15, color="#555")
    ax.xaxis.label.set_color(_TEXT_COLOR)
    ax.yaxis.label.set_color(_TEXT_COLOR)


def _fig_to_b64(fig) -> str:
    """Convert matplotlib figure to base64 PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=_DARK_BG, edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _make_fan_chart_b64(data: np.ndarray, title: str) -> str:
    T = data.shape[1]
    x = np.arange(T)

    p5  = np.percentile(data, 5, axis=0)
    p25 = np.percentile(data, 25, axis=0)
    p50 = np.median(data, axis=0)
    p75 = np.percentile(data, 75, axis=0)
    p95 = np.percentile(data, 95, axis=0)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.patch.set_facecolor(_DARK_BG)
    _style_ax(ax, title)

    ax.fill_between(x, p5, p95, alpha=0.12, color=_ACCENT2, label="5–95%")
    ax.fill_between(x, p25, p75, alpha=0.30, color=_ACCENT2, label="25–75%")
    ax.plot(x, p50, color=_ACCENT, linewidth=2.2, label="Median")
    ax.set_xlabel("Period")
    ax.set_xticks(x)
    ax.set_xticklabels(_PERIOD_LABELS[:T], fontsize=7, color="#aaa")
    ax.legend(fontsize=7, facecolor=_CARD_BG, edgecolor="#444",
              labelcolor=_TEXT_COLOR, loc="upper left")

    return _fig_to_b64(fig)


def _make_terminal_dist_b64(results) -> str:
    panels = [
        ("Consumer Share", results.Y[:, -1] / (results.GDP[:, -1] + 1e-12)),
        ("Unemployment", results.U[:, -1]),
        ("Profit Share", results.pi[:, -1]),
        ("Wellbeing", results.W[:, -1]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    fig.patch.set_facecolor(_DARK_BG)

    for ax, (label, vals) in zip(axes.ravel(), panels):
        _style_ax(ax, label)
        ax.hist(vals, bins=50, color=_ACCENT, alpha=0.75, edgecolor=_CARD_BG, linewidth=0.5)
        ax.axvline(np.median(vals), color="#ff6b6b", ls="--", lw=1.3, label="Median")
        ax.legend(fontsize=7, facecolor=_CARD_BG, edgecolor="#444", labelcolor=_TEXT_COLOR)

    fig.suptitle("Terminal-Period Distributions (t = T)", fontsize=13,
                 fontweight="bold", color=_TEXT_COLOR)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    return _fig_to_b64(fig)


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🚀  Simulation server running at http://localhost:5000\n")
    app.run(debug=True, port=5000)
