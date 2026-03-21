"""
ShaderForge Runner — round-based optimization loop.

    foothold.md → [Proposer → Coder+Exec (×N) → Analyst] → repeat

Each round:
  1. Proposer designs 3-5 experiments (controlled, isolating variables)
  2. Coder+Executor implements & benchmarks each experiment
  3. Analyst compares all results, updates champion, extracts findings
  4. Feed findings into the next round

Phases: explore → focus → polish
"""

import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import yaml

from . import display
from .llm import LLM, load_prompt
from .executor import execute_variant, compare_vs_baseline
from .agents.proposer import run_proposer
from .agents.coder_executor import run_experiment
from .agents.analyst import run_analyst


def run(config_path: str = "config.yaml"):
    """Main entry point."""
    config = yaml.safe_load(Path(config_path).read_text())
    foothold = Path("foothold.md").read_text()

    # --- Init ---
    display.banner("ShaderForge")
    display.metric("Project", config.get("project", {}).get("name", "unnamed"))

    # GPU profile (user provides gpu_profile.json via tools/vkquery)
    profile_path = config.get("gpu_profile", "gpu_profile.json")
    if not Path(profile_path).exists():
        display.error(f"GPU profile not found: {profile_path}")
        display.error("Run: just -f tools/vkquery/justfile query")
        return
    profile = json.loads(Path(profile_path).read_text())
    display.metric("GPU", profile.get("device_name", "unknown"))

    # LLM
    llm = LLM(config.get("llm", {}))

    # Baseline measurement
    display.phase("Baseline", "Measuring...")
    baseline_results = _measure_baseline(config, profile)
    if not baseline_results:
        display.error("Baseline measurement failed. Fix harness before running.")
        return

    baseline_gflops = _best_gflops(baseline_results)
    display.metric("Baseline", f"{baseline_gflops:.1f}", "GFLOP/s")

    # Load baseline shader source as initial champion source
    baseline_shader_path = config["harness"]["baseline_shader"]
    baseline_source = Path(baseline_shader_path).read_text()

    # Load reference shaders (user-provided examples)
    references = _load_references()
    if references:
        display.dim(f"Loaded {len(references)} reference shader(s)")
        for name in references:
            display.dim(f"  - {name}")

    # Load lessons from prior runs
    lessons = _load_lessons()
    if lessons:
        display.dim(f"Loaded {len(lessons)} lessons from prior runs")

    # --- State ---
    max_rounds = config.get("execution", {}).get("max_rounds", 5)
    champion = None  # None means baseline is champion
    phase = "explore"
    round_reports = []  # analyst reports from each round
    all_findings = []  # accumulated findings across rounds

    for round_num in range(max_rounds):
        round_dir = f"artifacts/round-{round_num:03d}"
        Path(round_dir).mkdir(parents=True, exist_ok=True)

        # --- Resume: skip completed rounds ---
        cached_report = _try_load_round(round_dir)
        if cached_report:
            display.dim(f"Round {round_num}: resuming from cached artifacts")
            round_reports.append(cached_report)
            for f in cached_report.get("findings", []):
                all_findings.append(f)
            new_champ = cached_report.get("new_champion")
            if new_champ and new_champ.get("name"):
                # Try to restore champion shader source from disk
                exp_dir = Path(round_dir) / new_champ["name"]
                glsl_files = (
                    list(exp_dir.glob("*.comp.glsl")) if exp_dir.exists() else []
                )
                shader_src = (
                    glsl_files[0].read_text()
                    if glsl_files
                    else (champion["shader_source"] if champion else baseline_source)
                )
                champion = {
                    "name": new_champ["name"],
                    "gflops": new_champ.get("gflops", 0),
                    "shader_source": shader_src,
                    "round": round_num,
                }
            phase = cached_report.get("phase", phase)
            if cached_report.get("stop_recommendation"):
                display.banner(f"DONE at round {round_num} (cached)")
                break
            continue

        round_start = time.time()

        display.round_header(round_num, phase)

        # Determine champion source for this round
        champion_source = champion["shader_source"] if champion else baseline_source

        # === 1. Propose experiments ===
        display.phase("Proposer", f"Designing experiments (phase: {phase})...")
        proposal = run_proposer(
            llm,
            foothold,
            profile,
            champion,
            round_reports,
            lessons,
            round_num,
            phase,
            references=references,
        )
        _save(round_dir, "proposal.json", proposal)

        experiments = proposal.get("experiments", [])
        if not experiments:
            display.error("Proposer returned no experiments. Stopping.")
            break

        display.metric("Experiments", len(experiments))
        for i, exp in enumerate(experiments):
            display.dim(
                f"  [{i+1}] {exp.get('name', '?')}: {exp.get('variable_tested', '?')}"
            )

        # === 2. Code + Execute each experiment ===
        # TODO: Experiments are independent per round. Code generation could be
        # parallelized (ThreadPoolExecutor), but the repair loop couples LLM
        # calls with compilation. GPU benchmarks must stay sequential (one GPU).
        # For now, experiments run sequentially.
        experiment_results = []
        for i, exp in enumerate(experiments):
            exp_name = exp.get("name", f"exp_{i}")
            exp_dir = f"{round_dir}/{exp_name}"
            Path(exp_dir).mkdir(parents=True, exist_ok=True)

            display.phase(
                f"Experiment {i+1}/{len(experiments)}",
                f"{exp_name} — {exp.get('variable_tested', '?')}",
            )

            result = run_experiment(
                llm,
                foothold,
                exp,
                profile,
                champion_source,
                exp_dir,
                config,
                baseline_results,
                references=references,
            )

            # Save per-experiment artifacts
            _save(
                exp_dir,
                "result.json",
                {
                    "experiment": result["experiment"],
                    "compile_ok": result["compile_ok"],
                    "retries": result["retries"],
                    "errors": result["errors"],
                },
            )
            if result.get("metrics"):
                _save(exp_dir, "metrics.json", result["metrics"])
            if result.get("comparison"):
                _save(exp_dir, "comparison.json", result["comparison"])

            # Display result
            if result["compile_ok"] and result.get("metrics"):
                ok_results = [
                    r
                    for r in result["metrics"].get("size_results", [])
                    if r.get("status") == "ok"
                ]
                if ok_results:
                    best = max(ok_results, key=lambda r: r.get("gflops", 0))
                    gflops = best.get("gflops", 0)
                    delta = (
                        ((gflops - baseline_gflops) / baseline_gflops * 100)
                        if baseline_gflops > 0
                        else 0
                    )
                    sign = "+" if delta > 0 else ""
                    display.metric(
                        f"  {exp_name}",
                        f"{gflops:.1f} GFLOP/s ({sign}{delta:.1f}% vs baseline)",
                    )
                else:
                    display.warn(f"  {exp_name}: no successful measurements")
            elif not result["compile_ok"]:
                display.error(f"  {exp_name}: compile failed")
            else:
                display.warn(f"  {exp_name}: no metrics")

            experiment_results.append(result)

        # === 3. Analyst ===
        display.phase("Analyst", "Comparing all experiments...")
        report = run_analyst(
            llm,
            foothold,
            experiment_results,
            champion,
            baseline_results,
            all_findings,
            round_num,
            phase,
        )
        _save(round_dir, "analyst_report.json", report)

        # Display findings
        for f in report.get("findings", []):
            display.metric(
                f"  {f.get('variable', '?')}",
                f"{f.get('conclusion', '?')} [{f.get('confidence', '?')}]",
            )

        # === 4. Update state ===

        # Update champion
        new_champ = report.get("new_champion")
        if new_champ and new_champ.get("name"):
            # Find the experiment result that matches
            for r in experiment_results:
                if r["experiment"].get("name") == new_champ["name"]:
                    champion = {
                        "name": new_champ["name"],
                        "gflops": new_champ.get("gflops", 0),
                        "shader_source": r.get("shader_source", champion_source),
                        "round": round_num,
                    }
                    display.success(
                        f"New champion: {champion['name']} "
                        f"({champion['gflops']:.1f} GFLOP/s)"
                    )
                    break

        # Update phase
        new_phase = report.get("phase", phase)
        if new_phase != phase:
            display.warn(f"Phase transition: {phase} → {new_phase}")
            display.dim(f"  Reason: {report.get('phase_reasoning', '?')}")
            phase = new_phase

        # Accumulate findings
        for f in report.get("findings", []):
            all_findings.append(f)

        # Save round report
        round_reports.append(report)

        # Health file
        _save(
            round_dir,
            "health.json",
            {
                "round": round_num,
                "phase": phase,
                "timestamp": datetime.now().isoformat(),
                "wall_time_sec": round(time.time() - round_start, 1),
                "llm_cost_usd": llm.total_cost,
                "num_experiments": len(experiments),
                "champion": champion.get("name") if champion else "baseline",
                "champion_gflops": (
                    champion.get("gflops", baseline_gflops)
                    if champion
                    else baseline_gflops
                ),
            },
        )

        # Next direction
        next_dir = report.get("next_direction", "")
        if next_dir:
            display.dim(f"Next direction: {next_dir}")

        # Check stop
        if report.get("stop_recommendation"):
            display.banner(f"DONE at round {round_num}")
            display.dim(f"Reason: {report.get('stop_reason', 'success criteria met')}")
            break

        display.separator()

    # --- Finalize ---
    _finalize(
        champion, baseline_results, baseline_gflops, all_findings, round_reports, llm
    )
    _save_lessons(round_reports, all_findings)

    display.separator()
    final_gflops = champion["gflops"] if champion else baseline_gflops
    display.metric(
        "Best ever",
        f"{final_gflops:.1f} GFLOP/s",
        f"(champion: {champion['name']})" if champion else "(baseline)",
    )
    display.cost_summary(llm.total_cost)
    display.dim("Artifacts in: artifacts/")


def _load_references() -> dict[str, str]:
    """Load reference shader files from references/ directory."""
    refs_dir = Path("references")
    if not refs_dir.exists():
        return {}
    refs = {}
    for f in sorted(refs_dir.glob("*.comp.glsl")):
        refs[f.stem] = f.read_text()
    return refs


def _try_load_round(round_dir: str) -> dict | None:
    """If a round completed previously, load its analyst report for resume."""
    report_path = Path(round_dir) / "analyst_report.json"
    if not report_path.exists():
        return None
    try:
        return json.loads(report_path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _measure_baseline(config: dict, profile: dict) -> list[dict]:
    """Run baseline shader to establish reference metrics."""
    harness_cfg = config["harness"]
    baseline_glsl = harness_cfg["baseline_shader"]

    result = execute_variant(baseline_glsl, "baseline", config)
    if not result.compile_ok:
        display.error(f"Baseline compile failed: {result.compile_errors}")
        return []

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


def _finalize(champion, baseline_results, baseline_gflops, findings, reports, llm):
    """Copy best shader to results/ directory."""
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    if champion and champion.get("shader_source"):
        (results_dir / "best_shader.comp.glsl").write_text(champion["shader_source"])

    summary = {
        "baseline_best_gflops": baseline_gflops,
        "best_gflops": champion["gflops"] if champion else baseline_gflops,
        "champion_name": champion["name"] if champion else "baseline",
        "total_rounds": len(reports),
        "total_experiments": sum(len(r.get("experiments_ranked", [])) for r in reports),
        "findings": findings,
        "total_llm_cost_usd": llm.total_cost,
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


def _save_lessons(reports: list[dict], findings: list[dict]):
    """Extract lessons from this run and append to global lessons file."""
    new_lessons = []

    # High-confidence findings become lessons
    for f in findings:
        if f.get("confidence") == "high":
            new_lessons.append(
                {
                    "severity": "info",
                    "lesson": f"{f.get('variable', '?')}: {f.get('conclusion', '?')} — {f.get('evidence', '')}",
                }
            )

    if new_lessons:
        with open("lessons.jsonl", "a") as fh:
            for lesson in new_lessons:
                fh.write(json.dumps(lesson) + "\n")


if __name__ == "__main__":
    import sys

    cfg = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    run(cfg)
