# Monte Carlo AI-Economy Simulation

An interactive, vectorized Monte Carlo simulation tool designed to model the long-term co-evolution of AI technology, labor markets, corporate profits, and government policy.

![App Preview](https://github.com/aseem-raspberry/AI_Economy_Simulation/raw/main/static/preview.png) *(Note: Add actual screenshot later)*

## 🚀 Key Features

- **High-Performance Engine**: Vectorized NumPy-based simulation for running tens of thousands of paths in seconds.
- **Interactive Web UI**: Modern Flask-based dashboard with:
  - **Plotly.js Visualizations**: Real-time, interactive fan charts and terminal distribution plots.
  - **Scenario Presets**: One-click application of complex scenarios (e.g., "UBI Future", "Rapid AI + Weak Policy").
  - **Scenario Comparison**: Save and overlay multiple simulation runs to compare outcomes.
  - **Real-Time Preview**: Lightweight background simulations as you adjust sliders.
- **Advanced Analysis**:
  - **Sobol Sensitivity Analysis**: Parallelized global sensitivity analysis to identify dominant drivers of economic risk.
  - **Correlation Explorer**: Terminal-period correlation heatmaps between all state variables.
  - **Risk Metrics**: Probabilistic tracking of "Demand Collapse" and "Debt/GDP Stress".
- **Data Export**: Download simulation summaries and terminal statistics as CSV.

## 🧠 Simulation Model

The model evolves several coupled state variables over a configurable time horizon (default 5–20 years in 6-month steps):

1.  **AI Capability ($C_t$)**: Stochastic exponential growth with mean-reverting shocks.
2.  **Adoption Rate ($A_t$)**: Bass diffusion model filtered by regulatory friction.
3.  **Labor Displacement ($L_t$)**: Sigmoid-based displacement driven by capability and adoption.
4.  **Unemployment ($U_t$)**: Interaction between displacement and a constant reallocation rate.
5.  **Redistribution ($R_t$)**: Adaptive government policy responding to unemployment triggers.
6.  **GDP ($GDP_t$)**: Productivity-enhanced growth vs. unemployment-driven demand drag.
7.  **Wellbeing ($W_t$)**: Aggregate mental wellbeing affected by unemployment and income levels.

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/aseem-raspberry/AI_Economy_Simulation.git
   cd AI_Economy_Simulation
   ```

2. **Set up a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🏃 Running the Application

### Web Dashboard
Launch the interactive dashboard:
```bash
python app.py
```
Then visit `http://localhost:5000` in your browser.

### CLI Mode (Research & Analysis)
Run a specific configuration and generate static plots:
```bash
python main.py --n-paths 10000 --periods 20 --sobol
```

## 🧪 Testing
Run the comprehensive test suite (28+ tests covering unit, integration, and API logic):
```bash
pytest tests.py -v
```

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
