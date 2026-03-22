/**
 * Monte Carlo AI-Economy Simulation — Frontend Controller
 * ========================================================
 */

// ── Default parameter values ────────────────────────────────────────────────
const DEFAULTS = {
    mu_C: 0.693, sigma_C: 0.15,
    A0: 0.05, p_innov: 0.01, q_imit_base: 0.30, friction: 0.15,
    alpha_L: 0.3, beta_L: 0.5, gamma_L: 3.0,
    U_base: 0.04, realloc_rate: 0.20,
    R0: 0.15, R_max: 0.60, U_threshold: 0.10, elasticity: 0.50, R_decay: 0.95,
    pi_base: 0.30, delta_pi: 0.15, lambda_pi: 0.20, sigma_pi: 0.02,
    kappa: 0.10, g_base: 0.01, psi_g: 0.10, omega_g: 0.30, sigma_g: 0.01,
};

// ── Plot tab configuration ──────────────────────────────────────────────────
const PLOT_TABS = [
    { key: "ai_capability", label: "AI Capability" },
    { key: "adoption", label: "Adoption" },
    { key: "unemployment", label: "Unemployment" },
    { key: "redistribution", label: "Redistribution" },
    { key: "gdp", label: "GDP" },
    { key: "profit_share", label: "Profit Share" },
    { key: "consumer_income", label: "Consumer Income" },
    { key: "wellbeing", label: "Wellbeing" },
    { key: "labor_displacement", label: "Displacement" },
    { key: "gdp_growth", label: "GDP Growth" },
    { key: "terminal_dist", label: "Distributions" },
];


// ── State ────────────────────────────────────────────────────────────────────
let currentPlots = {};
let activePlotKey = "ai_capability";


// ── Init ─────────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    initSliders();
    initGroupToggles();
    initPlotTabs();
    document.getElementById("btn-run").addEventListener("click", runSimulation);
    document.getElementById("btn-reset").addEventListener("click", resetDefaults);
});


// ── Slider initialization ────────────────────────────────────────────────────
function initSliders() {
    document.querySelectorAll("input[type=range]").forEach(slider => {
        const valueEl = document.getElementById(slider.id + "-val");
        if (valueEl) {
            valueEl.textContent = parseFloat(slider.value).toFixed(
                getDecimalPlaces(slider.step || "0.01")
            );
        }
        slider.addEventListener("input", () => {
            if (valueEl) {
                valueEl.textContent = parseFloat(slider.value).toFixed(
                    getDecimalPlaces(slider.step || "0.01")
                );
            }
        });
    });
}

function getDecimalPlaces(step) {
    const s = String(step);
    return s.includes(".") ? s.split(".")[1].length : 0;
}


// ── Accordion group toggles ─────────────────────────────────────────────────
function initGroupToggles() {
    document.querySelectorAll(".param-group-header").forEach(header => {
        header.addEventListener("click", () => {
            header.parentElement.classList.toggle("open");
        });
    });
    // Open first group by default
    const first = document.querySelector(".param-group");
    if (first) first.classList.add("open");
}


// ── Plot tabs ────────────────────────────────────────────────────────────────
function initPlotTabs() {
    const container = document.getElementById("plot-tabs");
    container.innerHTML = "";
    PLOT_TABS.forEach(({ key, label }) => {
        const btn = document.createElement("button");
        btn.className = "plot-tab" + (key === activePlotKey ? " active" : "");
        btn.textContent = label;
        btn.dataset.key = key;
        btn.addEventListener("click", () => switchPlotTab(key));
        container.appendChild(btn);
    });
}

function switchPlotTab(key) {
    activePlotKey = key;
    document.querySelectorAll(".plot-tab").forEach(t => {
        t.classList.toggle("active", t.dataset.key === key);
    });
    const display = document.getElementById("plot-display");
    if (currentPlots[key]) {
        display.innerHTML = `<img src="data:image/png;base64,${currentPlots[key]}" alt="${key}">`;
    } else {
        display.innerHTML = `<p style="color: var(--text-muted);">Run simulation to see plots</p>`;
    }
}


// ── Run simulation ───────────────────────────────────────────────────────────
async function runSimulation() {
    const btn = document.getElementById("btn-run");
    const loader = document.getElementById("loading-overlay");

    btn.disabled = true;
    loader.classList.add("active");

    // Collect parameters from sliders
    const params = {};
    document.querySelectorAll("input[type=range]").forEach(slider => {
        params[slider.name] = parseFloat(slider.value);
    });
    params.n_paths = parseInt(document.getElementById("n-paths").value) || 10000;
    params.seed = parseInt(document.getElementById("seed").value) || 42;

    try {
        const response = await fetch("/api/simulate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(params),
        });

        if (!response.ok) throw new Error(`Server error: ${response.status}`);

        const data = await response.json();
        renderResults(data);
    } catch (err) {
        console.error(err);
        alert("Simulation failed: " + err.message);
    } finally {
        btn.disabled = false;
        loader.classList.remove("active");
    }
}


// ── Render results ───────────────────────────────────────────────────────────
function renderResults(data) {
    // Hide welcome, show results
    const welcome = document.getElementById("welcome-state");
    const results = document.getElementById("results");
    if (welcome) welcome.style.display = "none";
    results.classList.add("visible");

    // Config badge
    document.getElementById("config-badge").innerHTML = `
        <span>Paths: <strong>${data.config.n_paths.toLocaleString()}</strong></span>
        <span>Periods: <strong>${data.config.n_periods}</strong></span>
        <span>Seed: <strong>${data.config.seed}</strong></span>
    `;

    // Metrics cards
    const m = data.metrics;
    document.getElementById("metric-gini").textContent = m.gini_proxy.toFixed(4);
    document.getElementById("metric-demand").textContent = (m.demand_collapse_prob * 100).toFixed(1) + "%";
    document.getElementById("metric-debt").textContent = (m.debt_gdp_stress_prob * 100).toFixed(1) + "%";

    // Color code metrics
    colorMetric("metric-demand", m.demand_collapse_prob, [0, 0.05, 0.2]);
    colorMetric("metric-debt", m.debt_gdp_stress_prob, [0, 0.1, 0.3]);

    // Stats table
    const tbody = document.getElementById("stats-tbody");
    tbody.innerHTML = "";
    for (const [name, vals] of Object.entries(data.stats)) {
        const row = document.createElement("tr");
        row.innerHTML = `
            <td>${name}</td>
            <td>${vals.median}</td>
            <td>${vals.mean}</td>
            <td>${vals.p5}</td>
            <td>${vals.p95}</td>
        `;
        tbody.appendChild(row);
    }

    // Plots
    currentPlots = data.plots;
    switchPlotTab(activePlotKey);
}

function colorMetric(id, value, thresholds) {
    const el = document.getElementById(id);
    if (value <= thresholds[0]) {
        el.style.color = "var(--success)";
    } else if (value <= thresholds[1]) {
        el.style.color = "var(--warning)";
    } else {
        el.style.color = "var(--danger)";
    }
}


// ── Reset defaults ───────────────────────────────────────────────────────────
function resetDefaults() {
    for (const [key, val] of Object.entries(DEFAULTS)) {
        const slider = document.querySelector(`input[name="${key}"]`);
        if (slider) {
            slider.value = val;
            const disp = document.getElementById(slider.id + "-val");
            if (disp) {
                disp.textContent = val.toFixed(getDecimalPlaces(slider.step || "0.01"));
            }
        }
    }
    document.getElementById("n-paths").value = 10000;
    document.getElementById("seed").value = 42;
}
