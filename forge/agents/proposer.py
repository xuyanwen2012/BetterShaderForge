"""
Proposer agent — reads the research goal, GPU profile, and history of
prior iterations, then proposes the next shader optimization to try.
"""

import json
from pathlib import Path

from ..llm import LLM, load_prompt


def run_proposer(
    llm: LLM,
    foothold: str,
    gpu_profile: dict,
    history: list[dict],
    lessons: list[dict],
    iteration: int,
) -> dict:
    """
    Propose the next experiment.

    Returns:
        {
            "hypothesis": "Tiling with 16x16 tiles and shared memory preload...",
            "optimization_strategy": "shared_memory_tiling",
            "workgroup_size": [16, 16, 1],
            "tile_size": 16,
            "key_changes": ["Add shared memory tile", "Use barrier synchronization"],
            "expected_improvement": "~2-3x over naive at large sizes",
            "risk": "May not help at small sizes due to overhead"
        }
    """
    system = load_prompt("prompts/proposer.md")

    user_parts = [
        "## Research goal\n" + foothold,
        "\n## GPU profile\n```json\n" + json.dumps(gpu_profile, indent=2) + "\n```",
        f"\n## Iteration {iteration}",
    ]

    if history:
        # Summarize prior iterations (keep token count reasonable)
        summary = _summarize_history(history)
        user_parts.append("\n## Prior iterations\n" + summary)

    if lessons:
        recent = lessons[-5:]  # Last 5 lessons
        user_parts.append(
            "\n## Lessons from prior runs\n"
            + "\n".join(f"- [{l['severity']}] {l['lesson']}" for l in recent)
        )

    user = "\n".join(user_parts)
    return llm.call_json(system, user)


def _summarize_history(history: list[dict]) -> str:
    """Condense iteration history to avoid blowing context window."""
    lines = []
    for entry in history:
        verdict = entry.get("verdict", "?")
        plan = entry.get("plan", {})
        hypothesis = plan.get("hypothesis", "unknown")

        # Summarize best result
        size_results = entry.get("size_results", [])
        ok_results = [r for r in size_results if r.get("status") == "ok"]
        if ok_results:
            best = max(ok_results, key=lambda r: r.get("gflops", 0))
            perf = (
                f"best: {best.get('gflops', 0):.1f} GFLOP/s at size {best.get('size')}"
            )
        else:
            perf = "no successful measurements"

        warnings = entry.get("sanity_warnings", [])
        warn_str = f" | warnings: {warnings}" if warnings else ""

        lines.append(
            f"- Iter {entry.get('iteration', '?')}: {hypothesis} → {verdict} ({perf}{warn_str})"
        )

    return "\n".join(lines)
