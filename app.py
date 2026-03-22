"""
Flask backend for the Monte Carlo AI-Economy Simulation.

Serves the frontend and provides API endpoints for running simulations
with custom parameters and returning results + plots as JSON.
"""

import io
import os
import csv
import base64
import traceback
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataclasses import fields
from flask import Flask, render_template, request, jsonify
from simulation import SimulationConfig, run_simulation

app = Flask(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Scenario Presets
# ──────────────────────────────────────────────────────────────────────────────

PRESETS = {
    "default": {
        "label": "Default Baseline",
        "description": "Standard parameters — balanced AI growth with moderate policy response.",
        "params": {},  # all defaults
    },
    "rapid_ai_weak_policy": {
        "label": "Rapid AI + Weak Policy",
        "description": "Fast AI doubling, low regulatory friction, slow government response.",
        "params": {
            "mu_C": 1.10, "sigma_C": 0.20, "friction": 0.05,
            "elasticity": 0.20, "realloc_rate": 0.12, "U_threshold": 0.15,
        },
    },
    "regulated_transition": {
        "label": "Regulated Transition",
        "description": "Moderate AI growth with heavy regulation and strong safety nets.",
        "params": {
            "mu_C": 0.50, "friction": 0.30, "elasticity": 0.80,
            "realloc_rate": 0.30, "U_threshold": 0.07, "R0": 0.25, "R_max": 0.70,
        },
    },
    "ubi_future": {
        "label": "UBI Future",
        "description": "Generous universal redistribution with moderate AI growth.",
        "params": {
            "R0": 0.30, "R_max": 0.75, "U_threshold": 0.06, "elasticity": 0.90,
            "R_decay": 0.99, "mu_C": 0.693,
        },
    },
    "ai_winter": {
        "label": "AI Winter",
        "description": "Slow AI progress, low adoption, high regulatory friction.",
        "params": {
            "mu_C": 0.30, "sigma_C": 0.05, "p_innov": 0.003,
            "q_imit_base": 0.10, "friction": 0.35,
        },
    },
    "hypergrowth": {
        "label": "Hyper-Growth",
        "description": "Extremely fast AI with high productivity but major displacement risk.",
        "params": {
            "mu_C": 1.40, "sigma_C": 0.25, "q_imit_base": 0.60,
            "kappa": 0.25, "psi_g": 0.20, "alpha_L": 0.60, "beta_L": 0.70,
        },
    },
}


# ──────────────────────────────────────────────────────────────────────────────
# Validation
# ──────────────────────────────────────────────────────────────────────────────

# Define valid ranges for parameters
PARAM_BOUNDS = {
    "n_paths": (100, 50_000),
    "n_periods": (2, 40),
    "seed": (0, 999_999),
    "C0": (0.01, 10.0),
    "mu_C": (0.05, 2.0),
    "sigma_C": (0.01, 1.0),
    "A0": (0.001, 0.99),
    "p_innov": (0.001, 0.5),
    "q_imit_base": (0.01, 2.0),
    "q_cap_scale_max": (1.0, 20.0),
    "friction": (0.0, 1.0),
    "alpha_L": (0.01, 2.0),
    "beta_L": (0.01, 2.0),
    "gamma_L": (0.1, 10.0),
    "beta_noise_a": (0.5, 10.0),
    "beta_noise_b": (0.5, 10.0),
    "U_base": (0.0, 0.20),
    "realloc_rate": (0.01, 1.0),
    "R0": (0.0, 1.0),
    "R_max": (0.01, 1.0),
    "U_threshold": (0.01, 0.50),
    "elasticity": (0.01, 2.0),
    "R_decay": (0.5, 1.0),
    "pi_base": (0.05, 0.80),
    "delta_pi": (0.01, 1.0),
    "lambda_pi": (0.01, 1.0),
    "sigma_pi": (0.001, 0.2),
    "kappa": (0.01, 1.0),
    "GDP0": (0.1, 10.0),
    "g_base": (-0.05, 0.10),
    "psi_g": (0.01, 1.0),
    "omega_g": (0.01, 1.0),
    "sigma_g": (0.001, 0.1),
    "wb_weight_U": (0.0, 1.0),
    "wb_weight_cv": (0.0, 1.0),
    "wb_weight_dU": (0.0, 1.0),
    "wb_cv_window": (2, 10),
}


def _validate_and_build_config(data: dict) -> SimulationConfig:
    """
    Build a SimulationConfig from a dict, with type coercion and bounds checking.
    Raises ValueError with descriptive message on invalid input.
    """
    config_fields = {f.name: f for f in fields(SimulationConfig)}
    overrides = {}

    for key, value in data.items():
        if key not in config_fields:
            continue  # ignore unknown keys

        f = config_fields[key]
        try:
            if f.type in (int, "int"):
                typed_val = int(value)
            elif f.type in (float, "float"):
                typed_val = float(value)
            else:
                typed_val = value
        except (ValueError, TypeError):
            raise ValueError(f"Invalid value for '{key}': expected {f.type.__name__}, got '{value}'")

        # Bounds check
        if key in PARAM_BOUNDS:
            lo, hi = PARAM_BOUNDS[key]
            if not (lo <= typed_val <= hi):
                raise ValueError(f"Parameter '{key}' = {typed_val} is out of range [{lo}, {hi}]")

        overrides[key] = typed_val

    return SimulationConfig(**overrides)


# ──────────────────────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the single-page frontend."""
    return render_template("index.html")


@app.route("/api/presets", methods=["GET"])
def get_presets():
    """Return available scenario presets."""
    return jsonify(PRESETS)


@app.route("/api/simulate", methods=["POST"])
def simulate():
    """
    Run simulation with user-provided parameters.

    Accepts JSON body with any subset of SimulationConfig fields.
    Returns summary statistics, risk metrics, trajectory data, and base64 plots.
    """
    data = request.get_json(force=True, silent=True) or {}

    # If a preset is specified, merge its params first
    preset_key = data.pop("preset", None)
    if preset_key and preset_key in PRESETS:
        merged = dict(PRESETS[preset_key]["params"])
        merged.update(data)
        data = merged

    try:
        config = _validate_and_build_config(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    try:
        results = run_simulation(config)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Simulation failed: {str(e)}"}), 500

    # Build trajectory percentiles (full time-series)
    def _trajectory(arr):
        return {
            "p5": np.percentile(arr, 5, axis=0).tolist(),
            "p25": np.percentile(arr, 25, axis=0).tolist(),
            "median": np.median(arr, axis=0).tolist(),
            "p75": np.percentile(arr, 75, axis=0).tolist(),
            "p95": np.percentile(arr, 95, axis=0).tolist(),
        }

    traj_keys = [
        ("AI Capability", results.C),
        ("Adoption Rate", results.A),
        ("Labor Displacement", results.L),
        ("Unemployment", results.U),
        ("Redistribution", results.R),
        ("Profit Share", results.pi),
        ("GDP", results.GDP),
        ("Consumer Income", results.Y),
        ("GDP Growth", results.g),
        ("Wellbeing", results.W),
    ]

    trajectories = {}
    stats = {}
    for name, arr in traj_keys:
        traj = _trajectory(arr)
        trajectories[name] = traj
        # Derive terminal stats from the last element of each percentile
        stats[name] = {
            "median": round(traj["median"][-1], 4),
            "mean": round(float(np.mean(arr[:, -1])), 4),
            "p5": round(traj["p5"][-1], 4),
            "p95": round(traj["p95"][-1], 4),
        }

    # Correlation matrix of terminal values
    terminal_arrays = np.column_stack([arr[:, -1] for _, arr in traj_keys])
    with np.errstate(divide='ignore', invalid='ignore'):
        corr_matrix = np.corrcoef(terminal_arrays, rowvar=False)
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
    corr_labels = [name for name, _ in traj_keys]

    # Generate plots as base64 PNGs
    plots = {}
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

    plots["terminal_dist"] = _make_terminal_dist_b64(results)

    return jsonify({
        "stats": stats,
        "metrics": {
            "gini_proxy": round(float(results.gini_proxy), 4),
            "demand_collapse_prob": round(results.demand_collapse_prob, 4),
            "debt_gdp_stress_prob": round(results.debt_gdp_stress_prob, 4),
        },
        "trajectories": trajectories,
        "correlation": {
            "labels": corr_labels,
            "matrix": np.round(corr_matrix, 4).tolist(),
        },
        "plots": plots,
        "config": {
            "n_paths": config.n_paths,
            "n_periods": config.n_periods,
            "seed": config.seed,
        },
    })


@app.route("/api/export/csv", methods=["POST"])
def export_csv():
    """Export terminal statistics as a CSV download."""
    data = request.get_json(force=True, silent=True) or {}

    try:
        config = _validate_and_build_config(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    try:
        results = run_simulation(config)
    except Exception as e:
        return jsonify({"error": f"Simulation failed: {str(e)}"}), 500

    traj_keys = [
        ("AI Capability", results.C),
        ("Adoption Rate", results.A),
        ("Labor Displacement", results.L),
        ("Unemployment", results.U),
        ("Redistribution", results.R),
        ("Profit Share", results.pi),
        ("GDP", results.GDP),
        ("Consumer Income", results.Y),
        ("GDP Growth", results.g),
        ("Wellbeing", results.W),
    ]

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Variable", "Median", "Mean", "P5", "P95"])
    for name, arr in traj_keys:
        vals = arr[:, -1]
        writer.writerow([
            name,
            round(float(np.median(vals)), 6),
            round(float(np.mean(vals)), 6),
            round(float(np.percentile(vals, 5)), 6),
            round(float(np.percentile(vals, 95)), 6),
        ])

    writer.writerow([])
    writer.writerow(["Risk Metric", "Value"])
    writer.writerow(["Gini Proxy", round(float(results.gini_proxy), 6)])
    writer.writerow(["Demand Collapse Prob", round(results.demand_collapse_prob, 6)])
    writer.writerow(["Debt/GDP Stress Prob", round(results.debt_gdp_stress_prob, 6)])

    csv_string = output.getvalue()
    return csv_string, 200, {
        "Content-Type": "text/csv",
        "Content-Disposition": "attachment; filename=simulation_results.csv",
    }


# ──────────────────────────────────────────────────────────────────────────────
# Plot helpers (in-memory, base64)
# ──────────────────────────────────────────────────────────────────────────────

_PERIOD_LABELS = [f"{i * 6}mo" for i in range(41)]  # support up to 40 periods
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
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight",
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
    debug_mode = os.getenv("FLASK_DEBUG", "0") == "1"
    print("\n🚀  Simulation server running at http://localhost:5000\n")
    app.run(debug=debug_mode, port=5000)
