"""
ShaderForge Runner — the main orchestration loop.

    foothold.md → [Proposer → Coder → Execute → Reporter → Decision] → repeat

This is a deterministic loop. The LLM provides intelligence at each node,
but the sequencing is fixed. ITERATE loops back to Proposer; PIVOT resets
the hypothesis; DONE exits with the best artifacts.
"""

import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import yaml

from .llm import LLM, load_prompt
from .gpu_profile import detect_gpu_profile, save_profile, load_profile
from .executor import execute_variant, compare_vs_baseline
from .agents.proposer import run_proposer
from .agents.shader_coder import run_coder
from .agents.reporter import run_reporter


def run(config_path: str = "config.yaml"):
    """Main entry point."""
    config = yaml.safe_load(Path(config_path).read_text())
    foothold = Path("foothold.md").read_text()

    # --- Init ---
    print("=== ShaderForge ===")
    print(f"Project: {config.get('project', {}).get('name', 'unnamed')}")

    # GPU profile
    profile_path = "gpu_profile.json"
    if not Path(profile_path).exists():
        print("Detecting GPU...")
        harness_bin = config.get("harness", {}).get("binary")
        profile = detect_gpu_profile(harness_bin)
        save_profile(profile, profile_path)
    else:
        profile = load_profile(profile_path)
    print(f"GPU: {profile.get('device_name', 'unknown')}")

    # LLM
    llm = LLM(config["llm"])

    # Baseline measurement
    baseline_results = _measure_baseline(config, profile)
    if not baseline_results:
        print("ERROR: Baseline measurement failed. Fix harness before running.")
        return

    print(f"Baseline: {_best_gflops(baseline_results):.1f} GFLOP/s (best across sizes)")

    # Load lessons from prior runs
    lessons = _load_lessons()

    # --- Main loop ---
    history = []
    max_iter = config.get("execution", {}).get("max_iterations", 10)
    best_ever = {
        "gflops": _best_gflops(baseline_results),
        "iteration": -1,
        "shader": None,
    }
    pivot_count = 0

    for iteration in range(max_iter):
        iter_dir = f"artifacts/iter-{iteration:03d}"
        Path(iter_dir).mkdir(parents=True, exist_ok=True)
        start_time = time.time()

        print(f"\n--- Iteration {iteration} (pivot epoch {pivot_count}) ---")

        # 1. Propose
        print("  [Proposer] Generating experiment plan...")
        plan = run_proposer(llm, foothold, profile, history, lessons, iteration)
        _save(iter_dir, "plan.json", plan)
        print(f"  Strategy: {plan.get('optimization_strategy', '?')}")

        # 2. Code
        print("  [Coder] Generating GLSL shader...")
        baseline_src = Path(config["harness"]["baseline_shader"]).read_text()
        coder_result = run_coder(
            llm, foothold, plan, profile, baseline_src, iter_dir, config
        )
        _save(
            iter_dir,
            "coder_result.json",
            {
                "ok": coder_result["ok"],
                "retries": coder_result["retries"],
                "errors": coder_result["errors"],
            },
        )

        if not coder_result["ok"]:
            print(f"  [Coder] FAILED after {coder_result['retries']} retries")
            report = {
                "verdict": "ITERATE",
                "findings": "Shader failed to compile",
                "reasoning": f"Compile errors: {coder_result['errors']}",
                "suggestions": "Simplify the approach or fix the specific compilation errors",
            }
            _save(iter_dir, "report.json", report)
            _save_health(iter_dir, iteration, start_time, llm, coder_result, [], report)
            history.append(_history_entry(iteration, pivot_count, plan, [], report, []))
            continue

        print(f"  [Coder] OK (retries: {coder_result['retries']})")

        # 3. Execute
        print("  [Executor] Running on GPU...")
        variant_result = execute_variant(
            coder_result["glsl_path"],
            plan.get("optimization_strategy", "variant"),
            config,
        )
        _save(iter_dir, "metrics.json", variant_result.to_dict())

        ok_results = [r for r in variant_result.size_results if r.get("status") == "ok"]
        if ok_results:
            best = max(ok_results, key=lambda r: r.get("gflops", 0))
            print(
                f"  Best: {best.get('gflops', 0):.1f} GFLOP/s at size {best.get('size')}"
            )
        else:
            print("  No successful measurements")

        if variant_result.sanity_warnings:
            print(f"  Warnings: {variant_result.sanity_warnings}")

        # 4. Compare vs baseline
        comparison = compare_vs_baseline(variant_result.size_results, baseline_results)
        _save(iter_dir, "comparison.json", comparison)

        # 5. Report
        print("  [Reporter] Analyzing results...")
        report = run_reporter(
            llm,
            foothold,
            plan,
            variant_result.to_dict(),
            baseline_results,
            comparison,
            variant_result.sanity_warnings,
            history,
            iteration,
        )
        _save(iter_dir, "report.json", report)

        # Health file
        _save_health(
            iter_dir,
            iteration,
            start_time,
            llm,
            coder_result,
            variant_result.sanity_warnings,
            report,
        )

        # Track best ever
        if ok_results:
            iter_best = max(r.get("gflops", 0) for r in ok_results)
            if iter_best > best_ever["gflops"]:
                best_ever = {
                    "gflops": iter_best,
                    "iteration": iteration,
                    "shader": coder_result["glsl_path"],
                }

        # History
        entry = _history_entry(
            iteration,
            pivot_count,
            plan,
            variant_result.size_results,
            report,
            variant_result.sanity_warnings,
        )
        if ok_results:
            entry["best_gflops"] = max(r.get("gflops", 0) for r in ok_results)
        history.append(entry)

        # 6. Decision
        verdict = report.get("verdict", "ITERATE")
        print(f"  Verdict: {verdict}")
        print(f"  Reasoning: {report.get('reasoning', '')[:120]}...")

        if verdict == "DONE":
            print(f"\n=== DONE at iteration {iteration} ===")
            break
        elif verdict == "PIVOT":
            pivot_count += 1
            print(f"  Pivoting — new direction (epoch {pivot_count})")

    # --- Finalize ---
    _finalize(history, best_ever, baseline_results, llm)
    _save_lessons(history)

    print(
        f"\nBest ever: {best_ever['gflops']:.1f} GFLOP/s (iter {best_ever['iteration']})"
    )
    print(f"LLM tokens used: {llm.total_tokens}")
    print("Artifacts in: artifacts/")


def _measure_baseline(config: dict, profile: dict) -> list[dict]:
    """Run baseline shader to establish reference metrics."""
    harness_cfg = config["harness"]
    baseline_glsl = harness_cfg["baseline_shader"]

    result = execute_variant(baseline_glsl, "baseline", config)
    if not result.compile_ok:
        print(f"Baseline compile failed: {result.compile_errors}")
        return []

    # Save baseline results
    Path("artifacts").mkdir(exist_ok=True)
    _save("artifacts", "baseline_metrics.json", result.to_dict())

    return [r for r in result.size_results if r.get("status") == "ok"]


def _best_gflops(results: list[dict]) -> float:
    ok = [r.get("gflops", 0) for r in results if r.get("status") == "ok"]
    return max(ok) if ok else 0.0


def _save(directory: str, filename: str, data):
    Path(directory).mkdir(parents=True, exist_ok=True)
    path = Path(directory) / filename
    path.write_text(json.dumps(data, indent=2, default=str))


def _save_health(iter_dir, iteration, start_time, llm, coder_result, warnings, report):
    health = {
        "iteration": iteration,
        "timestamp": datetime.now().isoformat(),
        "wall_time_sec": round(time.time() - start_time, 1),
        "llm_tokens_total": llm.total_tokens,
        "coder_retries": coder_result.get("retries", 0),
        "compile_ok": coder_result.get("ok", False),
        "sanity_warnings": warnings,
        "verdict": report.get("verdict", "?"),
    }
    _save(iter_dir, "health.json", health)


def _history_entry(iteration, pivot_count, plan, size_results, report, warnings):
    return {
        "iteration": iteration,
        "pivot_epoch": pivot_count,
        "plan": {
            "hypothesis": plan.get("hypothesis"),
            "optimization_strategy": plan.get("optimization_strategy"),
        },
        "size_results": size_results,
        "verdict": report.get("verdict"),
        "suggestions": report.get("suggestions"),
        "sanity_warnings": warnings,
    }


def _finalize(history, best_ever, baseline_results, llm):
    """Copy best shader to results/ directory."""
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    if best_ever.get("shader") and Path(best_ever["shader"]).exists():
        shutil.copy2(best_ever["shader"], results_dir / "best_shader.comp.glsl")

    summary = {
        "baseline_best_gflops": _best_gflops(baseline_results),
        "best_gflops": best_ever["gflops"],
        "best_iteration": best_ever["iteration"],
        "total_iterations": len(history),
        "pivot_count": max((h.get("pivot_epoch", 0) for h in history), default=0),
        "total_llm_tokens": llm.total_tokens,
    }
    _save("results", "summary.json", summary)


def _load_lessons() -> list[dict]:
    path = Path("lessons.jsonl")
    if not path.exists():
        return []
    lessons = []
    for line in path.read_text().strip().split("\n"):
        if line.strip():
            try:
                lessons.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return lessons


def _save_lessons(history: list[dict]):
    """Extract lessons from this run and append to global lessons file."""
    new_lessons = []
    for entry in history:
        if entry.get("verdict") == "PIVOT":
            new_lessons.append(
                {
                    "severity": "warning",
                    "lesson": f"Strategy '{entry['plan'].get('optimization_strategy')}' "
                    f"did not work: {entry.get('suggestions', 'no details')}",
                }
            )
        for w in entry.get("sanity_warnings", []):
            new_lessons.append({"severity": "error", "lesson": w})

    if new_lessons:
        with open("lessons.jsonl", "a") as f:
            for l in new_lessons:
                f.write(json.dumps(l) + "\n")


if __name__ == "__main__":
    import sys

    cfg = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    run(cfg)
