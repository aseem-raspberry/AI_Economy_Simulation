"""
Tests for the Monte Carlo AI-Economy Simulation.

Covers:
- Core utility functions (_sigmoid, _compute_gini)
- Simulation engine (run_simulation with default and custom configs)
- API endpoints (Flask test client)
- Input validation
"""

import pytest
import numpy as np
import json

from simulation import SimulationConfig, SimulationResults, run_simulation, _sigmoid, _compute_gini


# ──────────────────────────────────────────────────────────────────────────────
# Unit Tests: Core Functions
# ──────────────────────────────────────────────────────────────────────────────

class TestSigmoid:
    """Tests for the numerically stable sigmoid function."""

    def test_at_zero(self):
        result = _sigmoid(np.array([0.0]))
        assert np.isclose(result[0], 0.5, atol=1e-10)

    def test_large_positive(self):
        result = _sigmoid(np.array([100.0]))
        assert np.isclose(result[0], 1.0, atol=1e-10)

    def test_large_negative(self):
        result = _sigmoid(np.array([-100.0]))
        assert np.isclose(result[0], 0.0, atol=1e-10)

    def test_symmetry(self):
        x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        result = _sigmoid(x)
        for i in range(len(x)):
            assert np.isclose(result[i] + result[-(i + 1)], 1.0, atol=1e-10)

    def test_vectorized(self):
        x = np.linspace(-10, 10, 1000)
        result = _sigmoid(x)
        assert result.shape == x.shape
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)
        # Should be monotonically increasing
        assert np.all(np.diff(result) >= 0)

    def test_no_nan(self):
        """Ensure no NaN values for extreme inputs."""
        x = np.array([-1000, -500, -100, 0, 100, 500, 1000], dtype=float)
        result = _sigmoid(x)
        assert not np.any(np.isnan(result))


class TestGini:
    """Tests for the Gini coefficient computation."""

    def test_perfect_equality(self):
        values = np.ones(1000)
        gini = _compute_gini(values)
        assert np.isclose(gini, 0.0, atol=0.01)

    def test_perfect_inequality(self):
        values = np.zeros(1000)
        values[-1] = 1000.0
        gini = _compute_gini(values)
        assert gini > 0.99

    def test_uniform_distribution(self):
        rng = np.random.default_rng(42)
        values = rng.uniform(0, 1, 10000)
        gini = _compute_gini(values)
        # Theoretical Gini for Uniform(0,1) is 1/3
        assert np.isclose(gini, 1.0 / 3.0, atol=0.02)

    def test_positive_result(self):
        values = np.array([1, 2, 3, 4, 5], dtype=float)
        gini = _compute_gini(values)
        assert gini > 0
        assert gini < 1


# ──────────────────────────────────────────────────────────────────────────────
# Integration Tests: Simulation Engine
# ──────────────────────────────────────────────────────────────────────────────

class TestSimulation:
    """Tests for the full simulation engine."""

    def test_default_config_runs(self):
        """Simulation with all defaults should complete without error."""
        config = SimulationConfig(n_paths=100, seed=42)
        results = run_simulation(config)
        assert isinstance(results, SimulationResults)

    def test_output_shapes(self):
        """Check all output arrays have correct shapes."""
        config = SimulationConfig(n_paths=200, n_periods=5, seed=42)
        results = run_simulation(config)

        assert results.C.shape == (200, 6)
        assert results.A.shape == (200, 6)
        assert results.L.shape == (200, 6)
        assert results.U.shape == (200, 6)
        assert results.R.shape == (200, 6)
        assert results.pi.shape == (200, 6)
        assert results.GDP.shape == (200, 6)
        assert results.Y.shape == (200, 6)
        assert results.g.shape == (200, 6)
        assert results.W.shape == (200, 6)

    def test_reproducibility(self):
        """Same seed should produce identical results."""
        config = SimulationConfig(n_paths=100, seed=42)
        r1 = run_simulation(config)
        r2 = run_simulation(config)
        np.testing.assert_array_equal(r1.C, r2.C)
        np.testing.assert_array_equal(r1.GDP, r2.GDP)

    def test_different_seeds(self):
        """Different seeds should produce different results."""
        r1 = run_simulation(SimulationConfig(n_paths=100, seed=42))
        r2 = run_simulation(SimulationConfig(n_paths=100, seed=123))
        assert not np.array_equal(r1.C, r2.C)

    def test_capability_grows(self):
        """AI capability should generally increase over time."""
        config = SimulationConfig(n_paths=500, seed=42)
        results = run_simulation(config)
        median_C = np.median(results.C, axis=0)
        assert median_C[-1] > median_C[0]

    def test_adoption_bounded(self):
        """Adoption rate should stay in [0, 1]."""
        config = SimulationConfig(n_paths=500, seed=42)
        results = run_simulation(config)
        assert np.all(results.A >= 0.0)
        assert np.all(results.A <= 1.0)

    def test_unemployment_nonnegative(self):
        """Unemployment should never be negative."""
        config = SimulationConfig(n_paths=500, seed=42)
        results = run_simulation(config)
        assert np.all(results.U >= 0.0)

    def test_no_nan_in_outputs(self):
        """No NaN values in any output array."""
        config = SimulationConfig(n_paths=200, seed=42)
        results = run_simulation(config)
        for arr_name in ['C', 'A', 'L', 'U', 'R', 'pi', 'GDP', 'Y', 'g', 'W']:
            arr = getattr(results, arr_name)
            assert not np.any(np.isnan(arr)), f"NaN found in {arr_name}"

    def test_risk_metrics_bounded(self):
        """Risk metrics should be sensible."""
        config = SimulationConfig(n_paths=200, seed=42)
        results = run_simulation(config)
        assert 0.0 <= results.demand_collapse_prob <= 1.0
        assert 0.0 <= results.debt_gdp_stress_prob <= 1.0
        assert isinstance(results.gini_proxy, float)

    def test_custom_periods(self):
        """Simulation should work with custom period counts."""
        config = SimulationConfig(n_paths=100, n_periods=20, seed=42)
        results = run_simulation(config)
        assert results.C.shape == (100, 21)


# ──────────────────────────────────────────────────────────────────────────────
# API Tests
# ──────────────────────────────────────────────────────────────────────────────

class TestAPI:
    """Tests for Flask API endpoints."""

    @pytest.fixture
    def client(self):
        from app import app
        app.config["TESTING"] = True
        with app.test_client() as c:
            yield c

    def test_index_page(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert b"AI-Economy Simulator" in response.data

    def test_presets_endpoint(self, client):
        response = client.get("/api/presets")
        assert response.status_code == 200
        data = response.get_json()
        assert "default" in data
        assert "rapid_ai_weak_policy" in data

    def test_simulate_default(self, client):
        response = client.post("/api/simulate",
                               data=json.dumps({"n_paths": 200, "seed": 42}),
                               content_type="application/json")
        assert response.status_code == 200
        data = response.get_json()
        assert "stats" in data
        assert "metrics" in data
        assert "trajectories" in data
        assert "correlation" in data

    def test_simulate_with_preset(self, client):
        response = client.post("/api/simulate",
                               data=json.dumps({"preset": "ubi_future", "n_paths": 100}),
                               content_type="application/json")
        assert response.status_code == 200
        data = response.get_json()
        assert data["metrics"]["gini_proxy"] is not None

    def test_simulate_invalid_params(self, client):
        response = client.post("/api/simulate",
                               data=json.dumps({"mu_C": 100.0}),
                               content_type="application/json")
        assert response.status_code == 400
        data = response.get_json()
        assert "error" in data

    def test_simulate_bad_type(self, client):
        response = client.post("/api/simulate",
                               data=json.dumps({"mu_C": "not_a_number"}),
                               content_type="application/json")
        assert response.status_code == 400

    def test_csv_export(self, client):
        response = client.post("/api/export/csv",
                               data=json.dumps({"n_paths": 100, "seed": 42}),
                               content_type="application/json")
        assert response.status_code == 200
        assert response.content_type == "text/csv"
        csv_text = response.data.decode()
        assert "Variable" in csv_text
        assert "Gini Proxy" in csv_text

    def test_empty_body(self, client):
        response = client.post("/api/simulate",
                               data="{}",
                               content_type="application/json")
        assert response.status_code == 200


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
