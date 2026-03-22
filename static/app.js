/**
 * Monte Carlo AI-Economy Simulation — Frontend Controller
 * ========================================================
 * Features: Plotly.js interactive charts, scenario presets, CSV export,
 * correlation heatmap, shareable URLs, real-time preview mode.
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
    n_periods: 10,
};

// ── Chart configuration ─────────────────────────────────────────────────────
const CHART_TABS = [
    { key: "AI Capability", label: "AI Capability", icon: "🧠" },
    { key: "Adoption Rate", label: "Adoption", icon: "📈" },
    { key: "Unemployment", label: "Unemployment", icon: "📉" },
    { key: "Redistribution", label: "Redistribution", icon: "🏛️" },
    { key: "GDP", label: "GDP", icon: "💰" },
    { key: "Profit Share", label: "Profit Share", icon: "📊" },
    { key: "Consumer Income", label: "Income", icon: "💳" },
    { key: "Wellbeing", label: "Wellbeing", icon: "❤️" },
    { key: "Labor Displacement", label: "Displacement", icon: "🔄" },
    { key: "GDP Growth", label: "GDP Growth", icon: "📈" },
    { key: "terminal_dist", label: "Distributions", icon: "📊" },
    { key: "correlation", label: "Correlation", icon: "🔗" },
];

// ── Plotly theme ─────────────────────────────────────────────────────────────
const PLOTLY_LAYOUT_BASE = {
    paper_bgcolor: "#0f1117",
    plot_bgcolor: "#1a1d26",
    font: { family: "Inter, sans-serif", color: "#e4e6eb", size: 12 },
    margin: { l: 55, r: 20, t: 40, b: 45 },
    xaxis: {
        gridcolor: "rgba(85,85,85,0.15)", zerolinecolor: "#333",
        tickfont: { color: "#aaa", size: 10 },
    },
    yaxis: {
        gridcolor: "rgba(85,85,85,0.15)", zerolinecolor: "#333",
        tickfont: { color: "#aaa", size: 10 },
    },
    legend: {
        bgcolor: "rgba(26,29,38,0.9)", bordercolor: "#444",
        font: { size: 10, color: "#e4e6eb" },
    },
    hoverlabel: {
        bgcolor: "#1a1d26", bordercolor: "#6c63ff",
        font: { family: "JetBrains Mono, monospace", size: 11, color: "#e4e6eb" },
    },
};

// ── State ────────────────────────────────────────────────────────────────────
let currentData = null;
let activeChartKey = "AI Capability";
let previewTimeout = null;
let presets = {};
let comparisonRuns = [];  // stored past runs for comparison


// ── Init ─────────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    initSliders();
    initGroupToggles();
    initChartTabs();
    loadPresets();
    loadParamsFromURL();

    document.getElementById("btn-run").addEventListener("click", () => runSimulation(false));
    document.getElementById("btn-reset").addEventListener("click", resetDefaults);
    document.getElementById("btn-export-csv").addEventListener("click", exportCSV);
    document.getElementById("btn-share").addEventListener("click", shareURL);

    const previewToggle = document.getElementById("preview-toggle");
    if (previewToggle) {
        previewToggle.addEventListener("change", (e) => {
            if (e.target.checked) enablePreviewMode();
            else disablePreviewMode();
        });
    }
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
            // Real-time preview if enabled
            if (document.getElementById("preview-toggle")?.checked) {
                triggerPreview();
            }
        });
    });
}

function getDecimalPlaces(step) {
    const s = String(step);
    return s.includes(".") ? s.split(".")[1].length : 0;
}


// ── Preview mode (lightweight 500-path sim on slider change) ─────────────────
function triggerPreview() {
    clearTimeout(previewTimeout);
    previewTimeout = setTimeout(() => runSimulation(true), 400);
}

function enablePreviewMode() {
    // Show indicator
    const ind = document.getElementById("preview-indicator");
    if (ind) ind.style.display = "flex";
}

function disablePreviewMode() {
    clearTimeout(previewTimeout);
    const ind = document.getElementById("preview-indicator");
    if (ind) ind.style.display = "none";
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


// ── Chart tabs ───────────────────────────────────────────────────────────────
function initChartTabs() {
    const container = document.getElementById("plot-tabs");
    container.innerHTML = "";
    CHART_TABS.forEach(({ key, label, icon }) => {
        const btn = document.createElement("button");
        btn.className = "plot-tab" + (key === activeChartKey ? " active" : "");
        btn.innerHTML = `<span class="tab-icon">${icon}</span>${label}`;
        btn.dataset.key = key;
        btn.addEventListener("click", () => switchChartTab(key));
        container.appendChild(btn);
    });
}

function switchChartTab(key) {
    activeChartKey = key;
    document.querySelectorAll(".plot-tab").forEach(t => {
        t.classList.toggle("active", t.dataset.key === key);
    });
    renderActiveChart();
}

function renderActiveChart() {
    if (!currentData) return;

    const container = document.getElementById("plot-display");
    container.innerHTML = "";

    const chartDiv = document.createElement("div");
    chartDiv.id = "plotly-chart";
    chartDiv.style.width = "100%";
    chartDiv.style.minHeight = "380px";
    container.appendChild(chartDiv);

    if (activeChartKey === "terminal_dist") {
        renderTerminalDistributions(chartDiv);
    } else if (activeChartKey === "correlation") {
        renderCorrelationHeatmap(chartDiv);
    } else {
        renderFanChart(chartDiv, activeChartKey);
    }
}


// ── Plotly fan chart ─────────────────────────────────────────────────────────
function renderFanChart(div, key) {
    const traj = currentData.trajectories[key];
    if (!traj) return;

    const n = traj.median.length;
    const x = Array.from({ length: n }, (_, i) => `${i * 6}mo`);

    const traces = [
        // 5-95% band
        {
            x, y: traj.p5, mode: "lines", line: { width: 0 },
            showlegend: false, hoverinfo: "skip",
        },
        {
            x, y: traj.p95, mode: "lines", line: { width: 0 },
            fill: "tonexty", fillcolor: "rgba(0,210,255,0.08)",
            name: "5–95%", hoverinfo: "skip",
        },
        // 25-75% band
        {
            x, y: traj.p25, mode: "lines", line: { width: 0 },
            showlegend: false, hoverinfo: "skip",
        },
        {
            x, y: traj.p75, mode: "lines", line: { width: 0 },
            fill: "tonexty", fillcolor: "rgba(0,210,255,0.22)",
            name: "25–75%", hoverinfo: "skip",
        },
        // Median line
        {
            x, y: traj.median, mode: "lines+markers",
            line: { color: "#6c63ff", width: 2.5 },
            marker: { size: 4, color: "#6c63ff" },
            name: "Median",
            hovertemplate: "<b>%{x}</b><br>%{y:.4f}<extra></extra>",
        },
    ];

    // Add comparison runs if any
    comparisonRuns.forEach((run, idx) => {
        const compTraj = run.trajectories[key];
        if (compTraj) {
            const colors = ["#ff6b6b", "#ffd93d", "#6bcb77", "#4d96ff"];
            traces.push({
                x, y: compTraj.median, mode: "lines",
                line: { color: colors[idx % colors.length], width: 2, dash: "dot" },
                name: `Run ${idx + 1}`,
                hovertemplate: "<b>%{x}</b><br>%{y:.4f}<extra></extra>",
            });
        }
    });

    const layout = {
        ...PLOTLY_LAYOUT_BASE,
        title: { text: key, font: { size: 14, color: "#e4e6eb" } },
        xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, title: "Period" },
        yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: "Value" },
        hovermode: "x unified",
    };

    Plotly.newPlot(div, traces, layout, { responsive: true, displayModeBar: true, displaylogo: false });
}


// ── Terminal distributions ───────────────────────────────────────────────────
function renderTerminalDistributions(div) {
    const stats = currentData.stats;
    const keys = ["Unemployment", "Profit Share", "Consumer Income", "Wellbeing"];
    
    div.style.minHeight = "600px";

    const traces = keys.map((key, i) => ({
        x: currentData.trajectories[key]?.p5 ? undefined : undefined,
        type: "box",
        name: key,
        y: [
            stats[key].p5,
            stats[key].p5 + (stats[key].median - stats[key].p5) * 0.5,
            stats[key].median,
            stats[key].median + (stats[key].p95 - stats[key].median) * 0.5,
            stats[key].p95,
        ],
        marker: { color: ["#6c63ff", "#00d2ff", "#ff6b6b", "#ffd93d"][i] },
        boxpoints: false,
    }));

    // Use the matplotlib plot as fallback
    const plot = currentData.plots?.terminal_dist;
    if (plot) {
        div.innerHTML = `<img src="data:image/png;base64,${plot}" alt="terminal_dist" style="max-width:100%;border-radius:8px">`;
        return;
    }

    const layout = {
        ...PLOTLY_LAYOUT_BASE,
        title: { text: "Terminal-Period Distributions", font: { size: 14, color: "#e4e6eb" } },
    };

    Plotly.newPlot(div, traces, layout, { responsive: true, displaylogo: false });
}


// ── Correlation heatmap ──────────────────────────────────────────────────────
function renderCorrelationHeatmap(div) {
    const corr = currentData.correlation;
    if (!corr) return;

    const shortLabels = corr.labels.map(l => {
        const map = {
            "AI Capability": "AI Cap",
            "Adoption Rate": "Adoption",
            "Labor Displacement": "Displace",
            "Unemployment": "Unemp",
            "Redistribution": "Redist",
            "Profit Share": "Profit",
            "GDP": "GDP",
            "Consumer Income": "Income",
            "GDP Growth": "Growth",
            "Wellbeing": "Wellbeing",
        };
        return map[l] || l;
    });

    const trace = {
        z: corr.matrix,
        x: shortLabels,
        y: shortLabels,
        type: "heatmap",
        colorscale: [
            [0, "#ff5252"],
            [0.5, "#1a1d26"],
            [1, "#00d2ff"],
        ],
        zmin: -1, zmax: 1,
        text: corr.matrix.map(row => row.map(v => v.toFixed(2))),
        texttemplate: "%{text}",
        textfont: { size: 9, color: "#ccc" },
        hovertemplate: "<b>%{x}</b> vs <b>%{y}</b><br>ρ = %{z:.3f}<extra></extra>",
        colorbar: {
            title: "ρ",
            titlefont: { color: "#e4e6eb" },
            tickfont: { color: "#aaa" },
        },
    };

    const layout = {
        ...PLOTLY_LAYOUT_BASE,
        title: { text: "Terminal Correlation Matrix", font: { size: 14, color: "#e4e6eb" } },
        margin: { l: 80, r: 40, t: 50, b: 80 },
        xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, tickangle: -35 },
    };

    Plotly.newPlot(div, [trace], layout, { responsive: true, displaylogo: false });
}


// ── Load presets ─────────────────────────────────────────────────────────────
async function loadPresets() {
    try {
        const res = await fetch("/api/presets");
        presets = await res.json();
        renderPresetSelect();
    } catch (e) {
        console.warn("Could not load presets:", e);
    }
}

function renderPresetSelect() {
    const sel = document.getElementById("preset-select");
    if (!sel) return;
    sel.innerHTML = '<option value="">— Choose preset —</option>';
    for (const [key, preset] of Object.entries(presets)) {
        const opt = document.createElement("option");
        opt.value = key;
        opt.textContent = preset.label;
        opt.title = preset.description;
        sel.appendChild(opt);
    }
    sel.addEventListener("change", () => {
        if (sel.value && presets[sel.value]) {
            applyPreset(sel.value);
        }
    });
}

function applyPreset(key) {
    const preset = presets[key];
    if (!preset) return;

    // First reset to defaults
    resetDefaults(true);

    // Then apply preset overrides
    for (const [param, val] of Object.entries(preset.params)) {
        const slider = document.querySelector(`input[name="${param}"]`);
        if (slider) {
            slider.value = val;
            const disp = document.getElementById(slider.id + "-val");
            if (disp) {
                disp.textContent = parseFloat(val).toFixed(getDecimalPlaces(slider.step || "0.01"));
            }
        }
    }

    // Flash the applied indicator
    const badge = document.getElementById("preset-badge");
    if (badge) {
        badge.textContent = preset.label;
        badge.style.display = "inline-block";
        setTimeout(() => { badge.style.opacity = "1"; }, 10);
    }
}


// ── Collect current params ───────────────────────────────────────────────────
function collectParams(isPreview = false) {
    const params = {};
    document.querySelectorAll("input[type=range]").forEach(slider => {
        params[slider.name] = parseFloat(slider.value);
    });
    params.n_paths = isPreview ? 500 : (parseInt(document.getElementById("n-paths").value) || 10000);
    params.n_periods = parseInt(document.getElementById("n-periods")?.value) || 10;
    params.seed = parseInt(document.getElementById("seed").value) || 42;
    return params;
}


// ── Run simulation ───────────────────────────────────────────────────────────
async function runSimulation(isPreview = false) {
    const btn = document.getElementById("btn-run");
    const loader = document.getElementById("loading-overlay");

    if (!isPreview) {
        btn.disabled = true;
        loader.classList.add("active");
        // Update loading text with path count
        const pathCount = parseInt(document.getElementById("n-paths").value) || 10000;
        const loadingText = loader.querySelector(".loading-text");
        if (loadingText) {
            loadingText.textContent = `Running ${pathCount.toLocaleString()} Monte Carlo paths…`;
        }
    }

    const params = collectParams(isPreview);

    try {
        const response = await fetch("/api/simulate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(params),
        });

        if (!response.ok) {
            const errData = await response.json().catch(() => ({}));
            throw new Error(errData.error || `Server error: ${response.status}`);
        }

        const data = await response.json();

        if (data.error) {
            throw new Error(data.error);
        }

        currentData = data;
        renderResults(data, isPreview);
    } catch (err) {
        console.error(err);
        if (!isPreview) {
            showToast("Simulation failed: " + err.message, "error");
        }
    } finally {
        if (!isPreview) {
            btn.disabled = false;
            loader.classList.remove("active");
        }
    }
}


// ── Render results ───────────────────────────────────────────────────────────
function renderResults(data, isPreview = false) {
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
        ${isPreview ? '<span class="preview-tag">PREVIEW</span>' : ''}
    `;

    // Metrics cards
    const m = data.metrics;
    animateMetric("metric-gini", m.gini_proxy.toFixed(4));
    animateMetric("metric-demand", (m.demand_collapse_prob * 100).toFixed(1) + "%");
    animateMetric("metric-debt", (m.debt_gdp_stress_prob * 100).toFixed(1) + "%");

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

    // Render active chart
    renderActiveChart();
}

function animateMetric(id, newValue) {
    const el = document.getElementById(id);
    el.style.transition = "opacity 0.15s";
    el.style.opacity = "0";
    setTimeout(() => {
        el.textContent = newValue;
        el.style.opacity = "1";
    }, 150);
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


// ── Export CSV ────────────────────────────────────────────────────────────────
async function exportCSV() {
    if (!currentData) {
        showToast("Run a simulation first", "warning");
        return;
    }
    const params = collectParams();
    try {
        const response = await fetch("/api/export/csv", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(params),
        });
        const blob = await response.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "simulation_results.csv";
        a.click();
        URL.revokeObjectURL(url);
        showToast("CSV downloaded!", "success");
    } catch (e) {
        showToast("Export failed: " + e.message, "error");
    }
}


// ── Share URL ────────────────────────────────────────────────────────────────
function shareURL() {
    const params = collectParams();
    const url = new URL(window.location.origin);
    for (const [k, v] of Object.entries(params)) {
        if (DEFAULTS[k] !== undefined && v !== DEFAULTS[k]) {
            url.searchParams.set(k, v);
        } else if (k === "n_paths" && v !== 10000) {
            url.searchParams.set(k, v);
        } else if (k === "seed" && v !== 42) {
            url.searchParams.set(k, v);
        }
    }
    navigator.clipboard.writeText(url.toString()).then(() => {
        showToast("Shareable URL copied to clipboard!", "success");
    }).catch(() => {
        // Fallback
        prompt("Copy this URL:", url.toString());
    });
}

function loadParamsFromURL() {
    const params = new URLSearchParams(window.location.search);
    if (params.toString() === "") return;

    params.forEach((val, key) => {
        const slider = document.querySelector(`input[name="${key}"]`);
        if (slider) {
            slider.value = parseFloat(val);
            const disp = document.getElementById(slider.id + "-val");
            if (disp) {
                disp.textContent = parseFloat(val).toFixed(getDecimalPlaces(slider.step || "0.01"));
            }
        }
        if (key === "n_paths") document.getElementById("n-paths").value = parseInt(val);
        if (key === "seed") document.getElementById("seed").value = parseInt(val);
        if (key === "n_periods" && document.getElementById("n-periods")) {
            document.getElementById("n-periods").value = parseInt(val);
        }
    });
}


// ── Toast notifications ──────────────────────────────────────────────────────
function showToast(message, type = "info") {
    const container = document.getElementById("toast-container") || createToastContainer();
    const toast = document.createElement("div");
    toast.className = `toast toast-${type}`;
    const icons = { success: "✓", error: "✗", warning: "⚠", info: "ℹ" };
    toast.innerHTML = `<span class="toast-icon">${icons[type] || "ℹ"}</span>${message}`;
    container.appendChild(toast);
    requestAnimationFrame(() => toast.classList.add("visible"));
    setTimeout(() => {
        toast.classList.remove("visible");
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

function createToastContainer() {
    const c = document.createElement("div");
    c.id = "toast-container";
    c.style.cssText = "position:fixed;top:20px;right:20px;z-index:200;display:flex;flex-direction:column;gap:8px;";
    document.body.appendChild(c);
    return c;
}


// ── Save / Compare runs ─────────────────────────────────────────────────────
function saveCurrentRun() {
    if (!currentData) {
        showToast("Run a simulation first", "warning");
        return;
    }
    if (comparisonRuns.length >= 4) {
        comparisonRuns.shift();
    }
    comparisonRuns.push(JSON.parse(JSON.stringify(currentData)));
    updateComparisonBadge();
    showToast(`Run saved for comparison (${comparisonRuns.length}/4)`, "success");
}

function clearComparisons() {
    comparisonRuns = [];
    updateComparisonBadge();
    renderActiveChart();
    showToast("Comparisons cleared", "info");
}

function updateComparisonBadge() {
    const badge = document.getElementById("comparison-count");
    if (badge) badge.textContent = comparisonRuns.length;
}


// ── Reset defaults ───────────────────────────────────────────────────────────
function resetDefaults(silent = false) {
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
    if (document.getElementById("n-periods")) {
        document.getElementById("n-periods").value = 10;
    }

    const badge = document.getElementById("preset-badge");
    if (badge) { badge.style.display = "none"; badge.style.opacity = "0"; }
    const sel = document.getElementById("preset-select");
    if (sel) sel.value = "";

    if (!silent) showToast("Parameters reset to defaults", "info");
}
