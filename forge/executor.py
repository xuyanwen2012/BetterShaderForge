"""
GPU Executor for ShaderForge.

Compiles GLSL → SPIR-V, invokes the Vulkan harness binary, and parses
the output metrics. This module has NO LLM calls — it's pure tooling.
"""

import json
import math
import subprocess
import statistics
from pathlib import Path
from dataclasses import dataclass, field

from .validator import validate_and_compile


@dataclass
class RunResult:
    """Result of executing one shader variant across all problem sizes."""

    variant_name: str
    spv_path: str | None = None
    compile_ok: bool = False
    compile_errors: list = field(default_factory=list)
    size_results: list = field(default_factory=list)  # list of per-size dicts
    sanity_warnings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "variant_name": self.variant_name,
            "spv_path": self.spv_path,
            "compile_ok": self.compile_ok,
            "compile_errors": self.compile_errors,
            "size_results": self.size_results,
            "sanity_warnings": self.sanity_warnings,
        }


def execute_variant(
    glsl_path: str,
    variant_name: str,
    config: dict,
    work_per_thread: tuple[int, int] = (1, 1),
) -> RunResult:
    """
    Full execution pipeline for one shader variant:
    1. Compile GLSL → SPIR-V
    2. For each problem size: invoke harness, capture metrics
    3. Compute efficiency from peak_theoretical_gflops
    4. Run sanity checks on results
    """
    result = RunResult(variant_name=variant_name)
    harness_cfg = config["harness"]
    peak_gflops = config.get("harness", {}).get("peak_theoretical_gflops", 0)

    # --- Step 1: Compile ---
    comp = validate_and_compile(
        glsl_path,
        stage=harness_cfg.get("shader_stage", "comp"),
        glslang=config.get("execution", {}).get("glslang_path", "glslangValidator"),
    )
    result.compile_ok = comp["ok"]
    result.compile_errors = comp["errors"]
    result.spv_path = comp.get("spv_path")

    if not comp["ok"]:
        return result

    # --- Step 2: Run across problem sizes ---
    binary = harness_cfg["binary"]
    sizes = harness_cfg.get("problem_sizes", [1024])
    warmup = harness_cfg.get("warmup_dispatches", 20)
    dispatches = harness_cfg.get("timed_dispatches", 100)
    verify = harness_cfg.get("verify_correctness", True)
    timeout = config.get("execution", {}).get("timeout_sec", 120)
    wpt_x, wpt_y = work_per_thread

    for size in sizes:
        metrics_path = Path(glsl_path).parent / f"metrics_{variant_name}_{size}.json"

        cmd = [
            binary,
            "--shader",
            comp["spv_path"],
            "--size",
            str(size),
            "--warmup",
            str(warmup),
            "--dispatches",
            str(dispatches),
            "--output",
            str(metrics_path),
        ]
        if wpt_x > 1:
            cmd.extend(["--wpt-x", str(wpt_x)])
        if wpt_y > 1:
            cmd.extend(["--wpt-y", str(wpt_y)])
        if verify:
            cmd.append("--verify")

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            result.size_results.append(
                {
                    "size": size,
                    "status": "timeout",
                    "error": f"Harness timed out after {timeout}s",
                }
            )
            continue
        except FileNotFoundError:
            result.size_results.append(
                {
                    "size": size,
                    "status": "error",
                    "error": f"Harness binary not found: {binary}",
                }
            )
            return result  # No point continuing

        if proc.returncode != 0:
            result.size_results.append(
                {
                    "size": size,
                    "status": "crash",
                    "error": proc.stderr[:1000],
                    "exit_code": proc.returncode,
                }
            )
            continue

        # Parse metrics
        try:
            metrics = json.loads(metrics_path.read_text())
            metrics["size"] = size
            metrics["status"] = "ok"
            # Compute efficiency from peak (harness doesn't know peak)
            if peak_gflops > 0 and metrics.get("gflops", 0) > 0:
                metrics["efficiency"] = metrics["gflops"] / peak_gflops
            else:
                metrics["efficiency"] = 0.0
            result.size_results.append(metrics)
        except (json.JSONDecodeError, FileNotFoundError) as e:
            result.size_results.append(
                {
                    "size": size,
                    "status": "parse_error",
                    "error": str(e),
                }
            )

    # --- Step 3: Sanity checks ---
    result.sanity_warnings = _sanity_check(result.size_results)

    return result


def _sanity_check(size_results: list[dict]) -> list[str]:
    """Check for degenerate or suspicious results."""
    warnings = []

    for r in size_results:
        if r.get("status") != "ok":
            continue

        gflops = r.get("gflops", 0)
        efficiency = r.get("efficiency", 0)
        size = r.get("size", "?")

        # NaN / Inf check
        if (
            not isinstance(gflops, (int, float))
            or math.isnan(gflops)
            or math.isinf(gflops)
        ):
            warnings.append(f"NaN/Inf GFLOP/s at size {size}")

        # Zero or negative throughput
        if gflops <= 0:
            warnings.append(f"Zero/negative GFLOP/s ({gflops}) at size {size}")

        # Suspiciously high efficiency (measurement error?)
        if efficiency > 1.05:
            warnings.append(
                f"Efficiency > 105% ({efficiency:.1%}) at size {size} — check clock measurement"
            )

        # Correctness failure
        if r.get("correct") is False:
            warnings.append(
                f"CORRECTNESS FAILURE at size {size} — max_error={r.get('max_error')}"
            )

        # Check for constant dispatch times (degenerate/not actually running)
        times = r.get("dispatch_times_us", [])
        if len(times) > 5 and len(set(round(t, 1) for t in times)) == 1:
            warnings.append(
                f"All dispatch times identical at size {size} — likely measurement bug"
            )

    # Check for throughput scaling (should generally increase or plateau with size)
    ok_results = [r for r in size_results if r.get("status") == "ok"]
    if len(ok_results) >= 3:
        gflops_list = [r["gflops"] for r in ok_results]
        # If GFLOPS *decreases* at every larger size, something is wrong
        if all(
            gflops_list[i] > gflops_list[i + 1] for i in range(len(gflops_list) - 1)
        ):
            warnings.append(
                "GFLOP/s strictly decreasing with problem size — unusual, check memory allocation"
            )

    return warnings


def compare_vs_baseline(
    variant_results: list[dict], baseline_results: list[dict]
) -> dict:
    """
    Compare variant performance against baseline.
    Returns per-size deltas and statistical significance.
    """
    comparison = {}

    baseline_by_size = {
        r["size"]: r for r in baseline_results if r.get("status") == "ok"
    }

    for vr in variant_results:
        if vr.get("status") != "ok":
            continue
        size = vr["size"]
        br = baseline_by_size.get(size)
        if not br:
            continue

        v_gflops = vr["gflops"]
        b_gflops = br["gflops"]
        delta_pct = ((v_gflops - b_gflops) / b_gflops * 100) if b_gflops > 0 else 0

        # Paired t-test on dispatch times
        v_times = vr.get("dispatch_times_us", [])
        b_times = br.get("dispatch_times_us", [])
        sig = _paired_significance(v_times, b_times)

        comparison[size] = {
            "baseline_gflops": b_gflops,
            "variant_gflops": v_gflops,
            "delta_pct": round(delta_pct, 2),
            "statistically_significant": sig["significant"],
            "p_value": sig["p_value"],
        }

    return comparison


def _paired_significance(a: list[float], b: list[float]) -> dict:
    """Simple paired t-test. Returns significance at p < 0.05."""
    if len(a) < 5 or len(b) < 5:
        return {"significant": False, "p_value": 1.0}

    n = min(len(a), len(b))
    diffs = [a[i] - b[i] for i in range(n)]
    mean_d = statistics.mean(diffs)
    std_d = statistics.stdev(diffs)

    if std_d == 0:
        return {"significant": abs(mean_d) > 0, "p_value": 0.0 if mean_d != 0 else 1.0}

    t_stat = mean_d / (std_d / (n**0.5))
    # Approximate p-value using normal distribution for large n
    # (scipy.stats.ttest_rel is better but we avoid the dependency)
    import math

    p_approx = 2 * (1 - _norm_cdf(abs(t_stat)))

    return {"significant": p_approx < 0.05, "p_value": round(p_approx, 6)}


def _norm_cdf(x: float) -> float:
    """Approximate standard normal CDF."""
    import math

    return 0.5 * (1 + math.erf(x / math.sqrt(2)))
