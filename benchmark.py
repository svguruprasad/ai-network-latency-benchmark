"""Benchmark: Streaming AI inference latency across enterprise network paths.

Measures time-to-first-token (TTFT), total latency, inter-token latency,
and jitter for Bedrock ConverseStream across:
- Public endpoint (direct internet)
- VPC Interface Endpoint (PrivateLink)

Each configuration runs N iterations for statistical significance.
Results include mean, std, p50, p95, p99, and confidence intervals.
"""

import time
import json
import statistics
import math
from dataclasses import dataclass, field
from typing import Optional
import boto3


@dataclass
class StreamingMetrics:
    """Metrics from a single streaming call."""
    time_to_first_token_ms: float  # Time from request to first chunk
    total_latency_ms: float        # Time from request to last chunk
    inter_token_latencies_ms: list[float] = field(default_factory=list)
    token_count: int = 0
    input_chars: int = 0
    error: Optional[str] = None


@dataclass
class BenchmarkResult:
    """Aggregated results from N iterations."""
    network_path: str
    iterations: int
    ttft_ms: list[float] = field(default_factory=list)
    total_latency_ms: list[float] = field(default_factory=list)
    inter_token_p50_ms: list[float] = field(default_factory=list)
    errors: int = 0

    def mean_ttft(self) -> float:
        return statistics.mean(self.ttft_ms) if self.ttft_ms else 0

    def std_ttft(self) -> float:
        return statistics.stdev(self.ttft_ms) if len(self.ttft_ms) > 1 else 0

    def p50_ttft(self) -> float:
        return sorted(self.ttft_ms)[len(self.ttft_ms) // 2] if self.ttft_ms else 0

    def p95_ttft(self) -> float:
        return sorted(self.ttft_ms)[int(len(self.ttft_ms) * 0.95)] if self.ttft_ms else 0

    def p99_ttft(self) -> float:
        return sorted(self.ttft_ms)[int(len(self.ttft_ms) * 0.99)] if self.ttft_ms else 0

    def mean_total(self) -> float:
        return statistics.mean(self.total_latency_ms) if self.total_latency_ms else 0

    def std_total(self) -> float:
        return statistics.stdev(self.total_latency_ms) if len(self.total_latency_ms) > 1 else 0

    def confidence_interval_ttft(self, confidence: float = 0.95) -> tuple[float, float]:
        """95% confidence interval for mean TTFT."""
        if len(self.ttft_ms) < 2:
            return (0, 0)
        n = len(self.ttft_ms)
        mean = self.mean_ttft()
        se = self.std_ttft() / math.sqrt(n)
        # t-value for 95% CI approximation (large n)
        t_val = 1.96 if n > 30 else 2.045  # approximate
        return (mean - t_val * se, mean + t_val * se)


def measure_single_stream(
    client: boto3.client,
    model_id: str,
    prompt: str,
    max_tokens: int = 256,
) -> StreamingMetrics:
    """Measure latency of a single ConverseStream call."""
    input_chars = len(prompt)
    start_time = time.perf_counter()
    first_token_time = None
    inter_token_times = []
    last_chunk_time = start_time
    token_count = 0

    try:
        response = client.converse_stream(
            modelId=model_id,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": 0.1},
        )

        for event in response["stream"]:
            now = time.perf_counter()

            if "contentBlockDelta" in event:
                if first_token_time is None:
                    first_token_time = now
                else:
                    inter_token_times.append((now - last_chunk_time) * 1000)
                last_chunk_time = now
                token_count += 1

        end_time = time.perf_counter()

        if first_token_time is None:
            return StreamingMetrics(
                time_to_first_token_ms=0,
                total_latency_ms=(end_time - start_time) * 1000,
                input_chars=input_chars,
                error="No content chunks received",
            )

        return StreamingMetrics(
            time_to_first_token_ms=(first_token_time - start_time) * 1000,
            total_latency_ms=(end_time - start_time) * 1000,
            inter_token_latencies_ms=inter_token_times,
            token_count=token_count,
            input_chars=input_chars,
        )

    except Exception as e:
        end_time = time.perf_counter()
        return StreamingMetrics(
            time_to_first_token_ms=0,
            total_latency_ms=(end_time - start_time) * 1000,
            input_chars=input_chars,
            error=str(e),
        )


def run_benchmark(
    network_path: str,
    region: str = "us-east-1",
    model_id: str = "us.anthropic.claude-sonnet-4-6",
    prompt: str = "Explain the concept of distributed consensus in three sentences.",
    iterations: int = 50,
    max_tokens: int = 256,
    endpoint_url: Optional[str] = None,
) -> BenchmarkResult:
    """Run N iterations of streaming benchmark for a given network path."""

    if endpoint_url:
        client = boto3.client(
            "bedrock-runtime",
            region_name=region,
            endpoint_url=endpoint_url,
        )
    else:
        client = boto3.client("bedrock-runtime", region_name=region)

    result = BenchmarkResult(network_path=network_path, iterations=iterations)

    # Warmup (3 calls, discarded)
    for _ in range(3):
        measure_single_stream(client, model_id, prompt, max_tokens)

    # Measured iterations
    for i in range(iterations):
        metrics = measure_single_stream(client, model_id, prompt, max_tokens)

        if metrics.error:
            result.errors += 1
            continue

        result.ttft_ms.append(metrics.time_to_first_token_ms)
        result.total_latency_ms.append(metrics.total_latency_ms)

        if metrics.inter_token_latencies_ms:
            p50_inter = sorted(metrics.inter_token_latencies_ms)[
                len(metrics.inter_token_latencies_ms) // 2
            ]
            result.inter_token_p50_ms.append(p50_inter)

        # Progress
        if (i + 1) % 10 == 0:
            print(f"  [{network_path}] {i+1}/{iterations} complete")

    return result


def compare_paths(results: list[BenchmarkResult]) -> dict:
    """Statistical comparison between network paths."""
    if len(results) < 2:
        return {}

    baseline = results[0]  # First result is baseline (public)
    comparisons = {}

    for result in results[1:]:
        # Welch's t-test for difference in means
        n1, n2 = len(baseline.ttft_ms), len(result.ttft_ms)
        if n1 < 2 or n2 < 2:
            continue

        mean1, mean2 = baseline.mean_ttft(), result.mean_ttft()
        var1, var2 = baseline.std_ttft() ** 2, result.std_ttft() ** 2

        # Welch's t-statistic
        se = math.sqrt(var1 / n1 + var2 / n2)
        if se == 0:
            t_stat = 0
        else:
            t_stat = (mean2 - mean1) / se

        # Degrees of freedom (Welch-Satterthwaite)
        if var1 / n1 + var2 / n2 == 0:
            df = n1 + n2 - 2
        else:
            num = (var1 / n1 + var2 / n2) ** 2
            denom = (var1 / n1) ** 2 / (n1 - 1) + (var2 / n2) ** 2 / (n2 - 1)
            df = num / denom if denom > 0 else n1 + n2 - 2

        overhead_ms = mean2 - mean1
        overhead_pct = (overhead_ms / mean1 * 100) if mean1 > 0 else 0

        comparisons[result.network_path] = {
            "overhead_ms": overhead_ms,
            "overhead_pct": overhead_pct,
            "t_statistic": t_stat,
            "degrees_of_freedom": df,
            "significant_at_95": abs(t_stat) > 1.96,
            "baseline_mean_ms": mean1,
            "path_mean_ms": mean2,
        }

    return comparisons


def print_results(results: list[BenchmarkResult], comparisons: dict):
    """Print formatted results."""
    print("=" * 70)
    print("STREAMING AI LATENCY BENCHMARK RESULTS")
    print("=" * 70)

    for result in results:
        ci_low, ci_high = result.confidence_interval_ttft()
        print(f"\n--- {result.network_path} ({result.iterations} iterations, {result.errors} errors) ---")
        print(f"  TTFT:  mean={result.mean_ttft():.1f}ms  std={result.std_ttft():.1f}ms")
        print(f"         p50={result.p50_ttft():.1f}ms  p95={result.p95_ttft():.1f}ms  p99={result.p99_ttft():.1f}ms")
        print(f"         95% CI: [{ci_low:.1f}, {ci_high:.1f}] ms")
        print(f"  Total: mean={result.mean_total():.1f}ms  std={result.std_total():.1f}ms")
        if result.inter_token_p50_ms:
            mean_inter = statistics.mean(result.inter_token_p50_ms)
            print(f"  Inter-token p50: {mean_inter:.1f}ms")

    if comparisons:
        print(f"\n{'=' * 70}")
        print("STATISTICAL COMPARISON (vs {})".format(results[0].network_path))
        print("=" * 70)
        for path, comp in comparisons.items():
            sig = "YES" if comp["significant_at_95"] else "NO"
            print(f"\n  {path}:")
            print(f"    Overhead: {comp['overhead_ms']:.1f}ms ({comp['overhead_pct']:.1f}%)")
            print(f"    t-statistic: {comp['t_statistic']:.3f} (df={comp['degrees_of_freedom']:.0f})")
            print(f"    Significant at 95%: {sig}")


def main():
    """Run the full benchmark suite."""
    print("Starting streaming AI latency benchmark...")
    print("Model: Claude Sonnet 4, Region: us-east-1")
    print("Iterations: 50 per path (+ 3 warmup)\n")

    results = []

    # Path 1: Public endpoint (baseline)
    print("Running: Public endpoint (baseline)...")
    public_result = run_benchmark(
        network_path="Public Endpoint",
        iterations=50,
    )
    results.append(public_result)

    # Path 2: VPC Interface Endpoint
    # Uncomment and set endpoint_url when VPC endpoint is deployed
    # print("Running: VPC Interface Endpoint...")
    # vpc_result = run_benchmark(
    #     network_path="VPC Interface Endpoint",
    #     endpoint_url="https://vpce-xxx.bedrock-runtime.us-east-1.vpce.amazonaws.com",
    #     iterations=50,
    # )
    # results.append(vpc_result)

    # Statistical comparison
    comparisons = compare_paths(results)

    # Print results
    print_results(results, comparisons)

    # Save raw data
    output = {
        "config": {
            "model": "us.anthropic.claude-sonnet-4-20250514-v1:0",
            "region": "us-east-1",
            "iterations": 50,
            "prompt": "Explain the concept of distributed consensus in three sentences.",
            "max_tokens": 256,
        },
        "results": {},
    }
    for r in results:
        output["results"][r.network_path] = {
            "ttft_ms": r.ttft_ms,
            "total_latency_ms": r.total_latency_ms,
            "inter_token_p50_ms": r.inter_token_p50_ms,
            "errors": r.errors,
        }

    with open("benchmark_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nRaw data saved to benchmark_results.json")


if __name__ == "__main__":
    main()
