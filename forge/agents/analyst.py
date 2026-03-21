"""
Analyst agent — compares all experiment results from a round,
extracts structured findings, updates the champion, and recommends
the next direction.

Replaces the old Reporter agent which only looked at one shader.
"""

import json
from ..llm import LLM, load_prompt


def run_analyst(
    llm: LLM,
    foothold: str,
    experiment_results: list[dict],
    champion: dict | None,
    baseline_results: list[dict],
    prior_findings: list[dict],
    round_num: int,
    phase: str,
) -> dict:
    """
    Analyze all experiment results from this round.

    Args:
        experiment_results: list of results from run_experiment()
        champion: current champion {"name", "gflops", "shader_source"}
        baseline_results: baseline benchmark data
        prior_findings: accumulated findings from all prior rounds
        phase: current phase

    Returns:
        {
            "round_summary": "...",
            "experiments_ranked": [...],
            "findings": [{"variable", "conclusion", "confidence", "evidence"}],
            "new_champion": {"name", "gflops", "reason"} | null,
            "phase": "explore" | "focus" | "polish",
            "phase_reasoning": "...",
            "next_direction": "...",
            "stop_recommendation": bool,
            "stop_reason": str | null,
        }
    """
    system = load_prompt("prompts/analyst.md")

    # Build compact experiment summaries (avoid dumping raw dispatch times)
    exp_summaries = []
    for r in experiment_results:
        exp = r.get("experiment", {})
        summary = {
            "name": exp.get("name", "?"),
            "hypothesis": exp.get("hypothesis", "?"),
            "variable_tested": exp.get("variable_tested", "?"),
            "compile_ok": r.get("compile_ok", False),
            "retries": r.get("retries", 0),
        }

        if r.get("metrics"):
            size_results = r["metrics"].get("size_results", [])
            ok_results = [s for s in size_results if s.get("status") == "ok"]
            summary["results_by_size"] = [
                {
                    "size": s["size"],
                    "gflops": s.get("gflops", 0),
                    "correct": s.get("correct", False),
                    "mean_time_us": s.get("mean_time_us", 0),
                }
                for s in ok_results
            ]
            if ok_results:
                best = max(ok_results, key=lambda s: s.get("gflops", 0))
                summary["best_gflops"] = best.get("gflops", 0)
                summary["best_size"] = best.get("size", 0)
            summary["sanity_warnings"] = r["metrics"].get("sanity_warnings", [])

        if r.get("comparison"):
            summary["vs_baseline"] = {
                size: {
                    "delta_pct": cmp.get("delta_pct", 0),
                    "significant": cmp.get("statistically_significant", False),
                }
                for size, cmp in r["comparison"].items()
            }

        if r.get("errors"):
            summary["errors"] = [e.get("message", str(e)) for e in r["errors"][:3]]

        exp_summaries.append(summary)

    # Champion info
    champion_str = (
        "Baseline (naive shader)"
        if not champion
        else (f"{champion.get('name', '?')} at {champion.get('gflops', 0):.1f} GFLOP/s")
    )

    # Baseline summary
    baseline_summary = [
        {"size": r["size"], "gflops": r.get("gflops", 0)}
        for r in baseline_results
        if r.get("status") == "ok"
    ]

    user = f"""## Research goal
{foothold}

## Round {round_num} — Phase: {phase}

## Current champion: {champion_str}

## Baseline performance
```json
{json.dumps(baseline_summary, indent=2)}
```

## Experiment results (this round)
```json
{json.dumps(exp_summaries, indent=2)}
```

## Accumulated findings from prior rounds
{_format_findings(prior_findings)}

Analyze these results and produce your report.
"""

    report = llm.call_json(system, user)

    # Ensure required fields
    if "findings" not in report:
        report["findings"] = []
    if "phase" not in report:
        report["phase"] = phase
    if "stop_recommendation" not in report:
        report["stop_recommendation"] = False

    return report


def _format_findings(findings: list[dict]) -> str:
    """Format accumulated findings for the prompt."""
    if not findings:
        return "No prior findings — this is the first round."

    lines = []
    for f in findings:
        conf = f.get("confidence", "?")
        lines.append(f"- {f.get('variable', '?')}: {f.get('conclusion', '?')} [{conf}]")
    return "\n".join(lines)
