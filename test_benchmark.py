"""Tests for the streaming AI latency benchmark.

Tests cover:
- Metrics calculation correctness
- Statistical functions (CI, t-test)
- Edge cases (empty results, single iteration)
- Comparison logic
"""

import math
import statistics
from benchmark import (
    StreamingMetrics,
    BenchmarkResult,
    compare_paths,
)


# --- StreamingMetrics tests ---

def test_metrics_basic():
    """Metrics store values correctly."""
    m = StreamingMetrics(
        time_to_first_token_ms=150.0,
        total_latency_ms=2000.0,
        inter_token_latencies_ms=[10.0, 12.0, 11.0],
        token_count=50,
        input_chars=100,
    )
    assert m.time_to_first_token_ms == 150.0
    assert m.total_latency_ms == 2000.0
    assert m.token_count == 50
    assert len(m.inter_token_latencies_ms) == 3


def test_metrics_error():
    """Error metrics have zero TTFT."""
    m = StreamingMetrics(
        time_to_first_token_ms=0,
        total_latency_ms=100.0,
        input_chars=50,
        error="Timeout",
    )
    assert m.error == "Timeout"
    assert m.time_to_first_token_ms == 0


# --- BenchmarkResult statistical tests ---

def test_result_mean_ttft():
    """Mean TTFT calculated correctly."""
    r = BenchmarkResult(network_path="test", iterations=5)
    r.ttft_ms = [100.0, 110.0, 105.0, 95.0, 90.0]
    assert r.mean_ttft() == 100.0


def test_result_std_ttft():
    """Standard deviation calculated correctly."""
    r = BenchmarkResult(network_path="test", iterations=5)
    r.ttft_ms = [100.0, 100.0, 100.0, 100.0, 100.0]
    assert r.std_ttft() == 0.0


def test_result_std_ttft_nonzero():
    """Non-zero std for varying data."""
    r = BenchmarkResult(network_path="test", iterations=3)
    r.ttft_ms = [100.0, 200.0, 300.0]
    expected_std = statistics.stdev([100.0, 200.0, 300.0])
    assert abs(r.std_ttft() - expected_std) < 0.001


def test_result_percentiles():
    """Percentiles calculated correctly."""
    r = BenchmarkResult(network_path="test", iterations=100)
    r.ttft_ms = list(range(1, 101))  # 1 to 100
    # index 50 in sorted 100-element list = 51st value
    assert r.p50_ttft() == 51
    assert r.p95_ttft() == 96
    assert r.p99_ttft() == 100


def test_result_confidence_interval():
    """95% CI narrows with more data."""
    r_small = BenchmarkResult(network_path="test", iterations=10)
    r_small.ttft_ms = [100.0, 110.0, 105.0, 95.0, 90.0, 108.0, 102.0, 97.0, 103.0, 99.0]

    r_large = BenchmarkResult(network_path="test", iterations=100)
    r_large.ttft_ms = [100.0 + (i % 20 - 10) for i in range(100)]

    ci_small = r_small.confidence_interval_ttft()
    ci_large = r_large.confidence_interval_ttft()

    width_small = ci_small[1] - ci_small[0]
    width_large = ci_large[1] - ci_large[0]

    # Larger sample should have narrower CI
    assert width_large < width_small


def test_result_confidence_interval_contains_mean():
    """CI contains the mean."""
    r = BenchmarkResult(network_path="test", iterations=50)
    r.ttft_ms = [100.0 + (i % 10) for i in range(50)]
    ci = r.confidence_interval_ttft()
    assert ci[0] <= r.mean_ttft() <= ci[1]


def test_result_empty():
    """Empty results return zeros."""
    r = BenchmarkResult(network_path="test", iterations=0)
    assert r.mean_ttft() == 0
    assert r.std_ttft() == 0
    assert r.p50_ttft() == 0


def test_result_single_iteration():
    """Single iteration: mean works, std is 0."""
    r = BenchmarkResult(network_path="test", iterations=1)
    r.ttft_ms = [150.0]
    assert r.mean_ttft() == 150.0
    assert r.std_ttft() == 0


# --- Statistical comparison tests ---

def test_compare_identical_paths():
    """Identical distributions show no significant difference."""
    r1 = BenchmarkResult(network_path="public", iterations=50)
    r1.ttft_ms = [100.0 + (i % 5) for i in range(50)]

    r2 = BenchmarkResult(network_path="vpc", iterations=50)
    r2.ttft_ms = [100.0 + (i % 5) for i in range(50)]

    comparisons = compare_paths([r1, r2])
    assert "vpc" in comparisons
    assert abs(comparisons["vpc"]["overhead_ms"]) < 1.0
    assert not comparisons["vpc"]["significant_at_95"]


def test_compare_different_paths():
    """Different distributions show significant difference."""
    r1 = BenchmarkResult(network_path="public", iterations=50)
    r1.ttft_ms = [100.0 + (i % 5) for i in range(50)]  # mean ~102

    r2 = BenchmarkResult(network_path="vpc", iterations=50)
    r2.ttft_ms = [150.0 + (i % 5) for i in range(50)]  # mean ~152

    comparisons = compare_paths([r1, r2])
    assert comparisons["vpc"]["overhead_ms"] > 40.0
    assert comparisons["vpc"]["significant_at_95"]


def test_compare_overhead_percentage():
    """Overhead percentage calculated correctly."""
    r1 = BenchmarkResult(network_path="public", iterations=50)
    r1.ttft_ms = [100.0] * 50  # mean = 100

    r2 = BenchmarkResult(network_path="vpc", iterations=50)
    r2.ttft_ms = [120.0] * 50  # mean = 120

    comparisons = compare_paths([r1, r2])
    assert abs(comparisons["vpc"]["overhead_pct"] - 20.0) < 0.1


def test_compare_single_result():
    """Single result returns empty comparisons."""
    r1 = BenchmarkResult(network_path="public", iterations=50)
    r1.ttft_ms = [100.0] * 50
    comparisons = compare_paths([r1])
    assert comparisons == {}


def test_compare_welch_t_test_direction():
    """Positive t-stat means path is slower than baseline."""
    r1 = BenchmarkResult(network_path="public", iterations=50)
    r1.ttft_ms = [100.0 + (i % 3) for i in range(50)]  # slight variance around 100

    r2 = BenchmarkResult(network_path="vpc_slower", iterations=50)
    r2.ttft_ms = [200.0 + (i % 3) for i in range(50)]  # slight variance around 200

    r3 = BenchmarkResult(network_path="vpc_faster", iterations=50)
    r3.ttft_ms = [50.0 + (i % 3) for i in range(50)]  # slight variance around 50

    comp = compare_paths([r1, r2, r3])
    assert comp["vpc_slower"]["t_statistic"] > 0  # slower = positive
    assert comp["vpc_faster"]["t_statistic"] < 0  # faster = negative


# --- Edge case tests ---

def test_compare_high_variance():
    """High variance reduces significance."""
    r1 = BenchmarkResult(network_path="public", iterations=10)
    r1.ttft_ms = [50.0, 150.0, 80.0, 120.0, 90.0, 110.0, 70.0, 130.0, 60.0, 140.0]

    r2 = BenchmarkResult(network_path="vpc", iterations=10)
    r2.ttft_ms = [60.0, 160.0, 90.0, 130.0, 100.0, 120.0, 80.0, 140.0, 70.0, 150.0]

    comparisons = compare_paths([r1, r2])
    # Small difference + high variance = not significant
    assert not comparisons["vpc"]["significant_at_95"]


def test_result_mean_total():
    """Total latency mean works."""
    r = BenchmarkResult(network_path="test", iterations=3)
    r.total_latency_ms = [2000.0, 2100.0, 1900.0]
    assert r.mean_total() == 2000.0
