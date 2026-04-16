"""Tests for the 4 analysis tools: summary_stats, fit_regression, evaluate_formula, compute_distances."""

import asyncio
import json
import math
import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest

# Mock the copilot SDK before importing tools — it may not be installed in test env
_copilot_mock = ModuleType("copilot")
_copilot_mock.define_tool = lambda **kwargs: (lambda fn: fn)  # no-op decorator
_copilot_mock.session = MagicMock()
sys.modules.setdefault("copilot", _copilot_mock)
sys.modules.setdefault("copilot.session", _copilot_mock.session)

# Also mock dw_state since it pulls in discoveryworld internals
_dw_mock = ModuleType("dw_state")
_dw_mock.DWState = MagicMock
sys.modules.setdefault("dw_state", _dw_mock)

from tools import (  # noqa: E402
    summary_stats,
    fit_regression,
    evaluate_formula,
    compute_distances,
    SummaryStatsParams,
    FitRegressionParams,
    EvaluateFormulaParams,
    ComputeDistancesParams,
)


def _run(coro):
    """Helper to run an async tool in sync test context."""
    return json.loads(asyncio.get_event_loop().run_until_complete(coro))


@pytest.fixture(autouse=True)
def _event_loop():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    yield loop
    loop.close()


# ── summary_stats ────────────────────────────────────────────────────


class TestSummaryStats:
    def test_basic(self):
        result = _run(summary_stats(SummaryStatsParams(data=[1, 2, 3, 4, 5])))
        assert result["count"] == 5
        assert result["mean"] == 3.0
        assert result["median"] == 3.0
        assert result["min"] == 1.0
        assert result["max"] == 5.0

    def test_with_label(self):
        result = _run(summary_stats(SummaryStatsParams(data=[10, 20], label="temps")))
        assert result["label"] == "temps"
        assert result["mean"] == 15.0

    def test_single_value(self):
        result = _run(summary_stats(SummaryStatsParams(data=[42.0])))
        assert result["count"] == 1
        assert result["mean"] == 42.0
        assert result["stdev"] == 0.0

    def test_empty(self):
        result = _run(summary_stats(SummaryStatsParams(data=[])))
        assert "error" in result

    def test_quartiles(self):
        result = _run(summary_stats(SummaryStatsParams(data=[1, 2, 3, 4, 5, 6, 7, 8])))
        assert "Q1" in result
        assert "Q3" in result
        assert result["Q1"] < result["median"] < result["Q3"]


# ── fit_regression ───────────────────────────────────────────────────


class TestFitRegression:
    def test_linear_exact(self):
        """y = 3x + 2 should be recovered exactly."""
        x = [1, 2, 3, 4, 5]
        y = [3 * xi + 2 for xi in x]
        result = _run(fit_regression(FitRegressionParams(x=x, y=y, degree=1)))
        coeffs = result["coefficients"]
        assert abs(coeffs[0] - 3.0) < 1e-6, f"slope: {coeffs[0]}"
        assert abs(coeffs[1] - 2.0) < 1e-6, f"intercept: {coeffs[1]}"
        assert result["r_squared"] > 0.9999

    def test_quadratic_exact(self):
        """y = x^2 - x + 1 should be recovered exactly."""
        x = [0, 1, 2, 3, 4, 5]
        y = [xi**2 - xi + 1 for xi in x]
        result = _run(fit_regression(FitRegressionParams(x=x, y=y, degree=2)))
        coeffs = result["coefficients"]
        assert abs(coeffs[0] - 1.0) < 1e-6, f"a: {coeffs[0]}"
        assert abs(coeffs[1] - (-1.0)) < 1e-6, f"b: {coeffs[1]}"
        assert abs(coeffs[2] - 1.0) < 1e-6, f"c: {coeffs[2]}"
        assert result["r_squared"] > 0.9999

    def test_mismatched_lengths(self):
        result = _run(fit_regression(FitRegressionParams(x=[1, 2], y=[1])))
        assert "error" in result

    def test_degree_clamped(self):
        """Degree > 3 should be clamped to 3."""
        x = [1, 2, 3, 4, 5]
        y = [1, 4, 9, 16, 25]
        result = _run(fit_regression(FitRegressionParams(x=x, y=y, degree=10)))
        assert result["degree"] == 3

    def test_has_equation(self):
        x = [1, 2, 3]
        y = [2, 4, 6]
        result = _run(fit_regression(FitRegressionParams(x=x, y=y, degree=1)))
        assert "equation" in result
        assert "y = " in result["equation"]


# ── evaluate_formula ─────────────────────────────────────────────────


class TestEvaluateFormula:
    def test_simple_arithmetic(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="2 + 3 * 4", variables={}
        )))
        assert result["result"] == 14.0

    def test_with_variables(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="m * x + b", variables={"m": 3, "x": 5, "b": 2}
        )))
        assert result["result"] == 17.0

    def test_sqrt(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="sqrt(2 * G * M / R)",
            variables={"G": 6.674e-11, "M": 5.97e24, "R": 6.371e6},
        )))
        # Escape velocity of Earth ≈ 11,186 m/s
        assert 11000 < result["result"] < 11500

    def test_pi_constant(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="2 * pi * R", variables={"R": 1.0}
        )))
        assert abs(result["result"] - 2 * math.pi) < 1e-10

    def test_trig(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="sin(pi / 2)", variables={}
        )))
        assert abs(result["result"] - 1.0) < 1e-10

    def test_power(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="x ** 2 + 1", variables={"x": 3}
        )))
        assert result["result"] == 10.0

    # ── Security / injection tests ───────────────────────────────────

    def test_reject_import(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="__import__('os')", variables={}
        )))
        assert "error" in result

    def test_reject_open(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="open('file.txt')", variables={}
        )))
        assert "error" in result

    def test_reject_attribute_access(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="().__class__.__bases__", variables={}
        )))
        assert "error" in result

    def test_reject_eval(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="eval('1+1')", variables={}
        )))
        assert "error" in result

    def test_reject_exec(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="exec('x=1')", variables={}
        )))
        assert "error" in result

    def test_reject_dunder_subclasses(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="().__class__.__subclasses__()", variables={}
        )))
        assert "error" in result

    def test_reject_lambda(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="(lambda: 1)()", variables={}
        )))
        assert "error" in result

    def test_unknown_variable(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="x + 1", variables={}
        )))
        assert "error" in result
        assert "x" in result["error"]

    def test_division_by_zero(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="1 / 0", variables={}
        )))
        assert "error" in result

    def test_expression_too_long(self):
        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="x + " * 200, variables={"x": 1}
        )))
        assert "error" in result


# ── compute_distances ────────────────────────────────────────────────


class TestComputeDistances:
    def test_basic_2d(self):
        points = [[0, 0], [1, 0], [0, 1]]
        result = _run(compute_distances(ComputeDistancesParams(points=points)))
        assert "distance_table" in result
        assert "outlier" in result
        # All equidistant-ish, so any could be outlier
        assert result["outlier"]["label"].startswith("point_")

    def test_clear_outlier(self):
        """4 points clustered near origin + 1 far away."""
        points = [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [0.1, 0.1],
            [10.0, 10.0],  # outlier
        ]
        labels = ["a", "b", "c", "d", "outlier_point"]
        result = _run(compute_distances(ComputeDistancesParams(
            points=points, labels=labels
        )))
        assert result["outlier"]["label"] == "outlier_point"

    def test_3d_points(self):
        points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [100, 100, 100]]
        labels = ["a", "b", "c", "far"]
        result = _run(compute_distances(ComputeDistancesParams(
            points=points, labels=labels
        )))
        assert result["outlier"]["label"] == "far"

    def test_with_labels(self):
        points = [[0, 0], [1, 1]]
        labels = ["alpha", "beta"]
        result = _run(compute_distances(ComputeDistancesParams(
            points=points, labels=labels
        )))
        assert "alpha" in result["distance_table"]
        assert "beta" in result["distance_table"]["alpha"]

    def test_mismatched_dims(self):
        result = _run(compute_distances(ComputeDistancesParams(
            points=[[1, 2], [3, 4, 5]]
        )))
        assert "error" in result

    def test_too_few_points(self):
        result = _run(compute_distances(ComputeDistancesParams(points=[[1, 2]])))
        assert "error" in result

    def test_mismatched_labels(self):
        result = _run(compute_distances(ComputeDistancesParams(
            points=[[0, 0], [1, 1]], labels=["a"]
        )))
        assert "error" in result


# ── Proteomics-style integration test ────────────────────────────────


class TestProteomicsIntegration:
    """Simulate the proteomics scenario: 5 animals clustered + 1 outlier."""

    def test_proteomics_outlier_detection(self):
        # 5 animals clustered around (10, 20), 1 outlier at (50, 60)
        points = [
            [10.1, 20.2],  # spheroid
            [9.8, 19.9],   # echojelly
            [10.3, 20.1],  # vortisquid
            [9.9, 20.3],   # animaplant
            [10.0, 19.8],  # prismatic beast
            [50.0, 60.0],  # outlier animal
        ]
        labels = ["spheroid", "echojelly", "vortisquid", "animaplant", "prismatic_beast", "outlier_animal"]
        result = _run(compute_distances(ComputeDistancesParams(
            points=points, labels=labels
        )))
        assert result["outlier"]["label"] == "outlier_animal"


# ── Reactor Lab-style integration test ───────────────────────────────


class TestReactorLabIntegration:
    """Simulate the reactor lab: discover y = 2.5x + 10 from noisy measurements."""

    def test_linear_discovery(self):
        import random
        random.seed(42)
        # True relationship: resonance = 2.5 * density + 10
        densities = [10, 20, 30, 40]
        resonances = [2.5 * d + 10 + random.gauss(0, 0.5) for d in densities]

        result = _run(fit_regression(FitRegressionParams(
            x=densities, y=resonances, degree=1
        )))
        coeffs = result["coefficients"]
        # Should recover slope ≈ 2.5 and intercept ≈ 10
        assert abs(coeffs[0] - 2.5) < 1.0, f"slope: {coeffs[0]}"
        assert abs(coeffs[1] - 10.0) < 5.0, f"intercept: {coeffs[1]}"
        assert result["r_squared"] > 0.99


# ── Not Rocket Science-style integration test ────────────────────────


class TestRocketScienceIntegration:
    """Simulate escape velocity calculation: v_e = sqrt(2GM/R)."""

    def test_escape_velocity(self):
        G = 6.674e-11
        M = 5.972e24  # Earth mass
        R = 6.371e6   # Earth radius
        expected = math.sqrt(2 * G * M / R)

        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="sqrt(2 * G * M / R)",
            variables={"G": G, "M": M, "R": R},
        )))
        assert abs(result["result"] - expected) < 1.0

    def test_orbital_period(self):
        """T = 2 * pi * sqrt((R + h)^3 / (G * M))"""
        G = 6.674e-11
        M = 5.972e24
        R = 6.371e6
        h = 400e3  # 400 km orbit (ISS)
        expected = 2 * math.pi * math.sqrt((R + h)**3 / (G * M))

        result = _run(evaluate_formula(EvaluateFormulaParams(
            expression="2 * pi * sqrt((R + h)**3 / (G * M))",
            variables={"G": G, "M": M, "R": R, "h": h},
        )))
        assert abs(result["result"] - expected) < 1.0
