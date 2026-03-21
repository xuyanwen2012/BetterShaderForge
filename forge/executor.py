"""
GPU Executor for ShaderForge.

Compiles GLSL → SPIR-V, invokes the Vulkan harness binary, and parses
the output metrics. This module has NO LLM calls — it's pure tooling.

Benchmarking methodology matches NVIDIA vk_cooperative_matrix_perf:
  - Wall-clock timing around vkQueueSubmit + vkQueueWaitIdle
  - Separate warmup submits to ramp GPU clocks
  - Multiple dispatches batched in single timed command buffer
"""

import json
import math
import subprocess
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
    size_results: list = field(default_factory=list)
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
    3. Run sanity checks on results
    """
    result = RunResult(variant_name=variant_name)
    harness_cfg = config["harness"]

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
    warmup = harness_cfg.get("warmup_submits", 2)
    dispatches = harness_cfg.get("dispatches_per_batch", 10)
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
            return result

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
        size = r.get("size", "?")

        if (
            not isinstance(gflops, (int, float))
            or math.isnan(gflops)
            or math.isinf(gflops)
        ):
            warnings.append(f"NaN/Inf GFLOP/s at size {size}")

        if gflops <= 0:
            warnings.append(f"Zero/negative GFLOP/s ({gflops}) at size {size}")

        if r.get("correct") is False:
            warnings.append(
                f"CORRECTNESS FAILURE at size {size} — max_error={r.get('max_error')}"
            )

    # Check for throughput scaling
    ok_results = [r for r in size_results if r.get("status") == "ok"]
    if len(ok_results) >= 3:
        gflops_list = [r["gflops"] for r in ok_results]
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
    Returns per-size deltas (GFLOP/s comparison, no paired t-test since
    harness uses wall-clock batch timing).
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

        comparison[size] = {
            "baseline_gflops": b_gflops,
            "variant_gflops": v_gflops,
            "delta_pct": round(delta_pct, 2),
        }

    return comparison
