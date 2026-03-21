"""
Reporter agent — analyzes experiment metrics vs baseline,
produces structured report with verdict (ITERATE / PIVOT / DONE).
"""

import json
from ..llm import LLM, load_prompt


def run_reporter(
    llm: LLM,
    foothold: str,
    plan: dict,
    variant_results: dict,
    baseline_results: dict,
    comparison: dict,
    sanity_warnings: list[str],
    history: list[dict],
    iteration: int,
) -> dict:
    """
    Analyze results and decide next action.

    Returns:
        {
            "findings": "The tiling approach improved GFLOP/s by 45% at ...",
            "verdict": "ITERATE" | "PIVOT" | "DONE",
            "reasoning": "Why this verdict...",
            "suggestions": "For the next iteration, try...",
            "best_size": 2048,
            "best_gflops": 1247.3,
            "best_efficiency": 0.56
        }
    """
    system = load_prompt("prompts/reporter.md")

    user = f"""## Research goal
{foothold}

## Iteration {iteration}

## What was tried
Hypothesis: {plan.get('hypothesis', 'unknown')}
Strategy: {plan.get('optimization_strategy', 'unknown')}
Workgroup size: {plan.get('workgroup_size', 'unknown')}

## Results by problem size
```json
{json.dumps(variant_results, indent=2)}
```

## Comparison vs baseline
```json
{json.dumps(comparison, indent=2)}
```

## Sanity warnings
{chr(10).join(f'- {w}' for w in sanity_warnings) if sanity_warnings else 'None'}

## Iteration history (summary)
{_brief_history(history)}

Analyze these results and produce your report.
"""

    report = llm.call_json(system, user)

    # Ensure verdict is valid
    if report.get("verdict") not in ("ITERATE", "PIVOT", "DONE"):
        report["verdict"] = "ITERATE"  # safe default

    return report


def _brief_history(history: list[dict]) -> str:
    if not history:
        return "First iteration — no prior history."
    lines = []
    for h in history[-5:]:
        v = h.get("verdict", "?")
        gflops = h.get("best_gflops", "?")
        lines.append(f"Iter {h.get('iteration')}: verdict={v}, best={gflops} GFLOP/s")
    return "\n".join(lines)
