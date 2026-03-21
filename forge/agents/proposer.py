"""
Proposer agent — designs multiple experiments per round.

Reads the research goal, GPU profile, champion shader, and prior round
reports, then proposes 3-5 controlled experiments that each isolate
one variable.
"""

import json
from pathlib import Path

from ..llm import LLM, load_prompt


def run_proposer(
    llm: LLM,
    foothold: str,
    gpu_profile: dict,
    champion: dict | None,
    round_reports: list[dict],
    lessons: list[dict],
    round_num: int,
    phase: str = "explore",
    references: dict[str, str] | None = None,
) -> dict:
    """
    Propose a batch of experiments for this round.

    Args:
        champion: {"shader_source": str, "gflops": float, "name": str} or None
        round_reports: list of analyst reports from prior rounds
        phase: "explore" | "focus" | "polish"

    Returns:
        {
            "phase": "explore",
            "reasoning": "...",
            "experiments": [
                {
                    "name": "tile_16x16",
                    "hypothesis": "...",
                    "variable_tested": "tile_size",
                    "workgroup_size": [16, 16, 1],
                    "tile_size": 16,
                    "key_changes": [...],
                    "expected_outcome": "..."
                },
                ...
            ]
        }
    """
    system = load_prompt("prompts/proposer.md")

    user_parts = [
        "## Research goal\n" + foothold,
        "\n## GPU profile\n```json\n" + json.dumps(gpu_profile, indent=2) + "\n```",
        f"\n## Round {round_num}",
        f"\n## Current phase: {phase}",
    ]

    if champion:
        user_parts.append(
            f"\n## Current champion\n"
            f"Name: {champion.get('name', 'baseline')}\n"
            f"Best GFLOP/s: {champion.get('gflops', 0):.1f}\n"
            f"Round: {champion.get('round', '?')}\n"
            + _summarize_shader(champion.get("shader_source", ""))
        )
    else:
        user_parts.append(
            "\n## Current champion\nBaseline (naive shader) — no optimized champion yet."
        )

    if round_reports:
        user_parts.append(
            "\n## Prior round reports\n" + _summarize_reports(round_reports)
        )

    if references:
        ref_parts = []
        for name, source in references.items():
            ref_parts.append(f"### {name}\n```glsl\n{source}\n```")
        user_parts.append(
            "\n## Reference implementations (provided by user — learn from these)\n"
            + "\n".join(ref_parts)
        )

    if lessons:
        recent = lessons[-5:]
        user_parts.append(
            "\n## Lessons from prior runs\n"
            + "\n".join(f"- [{l['severity']}] {l['lesson']}" for l in recent)
        )

    user = "\n".join(user_parts)
    result = llm.call_json(system, user)

    # Ensure experiments list exists
    if "experiments" not in result or not isinstance(result.get("experiments"), list):
        result = {
            "phase": phase,
            "reasoning": result.get("reasoning", ""),
            "experiments": [result] if "name" in result else [],
        }

    return result


def _summarize_shader(source: str) -> str:
    """Extract key characteristics from GLSL source instead of dumping it all."""
    if not source:
        return ""
    import re

    lines = []

    # Workgroup size
    m = re.search(
        r"layout\s*\(\s*local_size_x\s*=\s*(\d+).*?local_size_y\s*=\s*(\d+)", source
    )
    if m:
        lines.append(f"Workgroup size: {m.group(1)}x{m.group(2)}")

    # Shared memory
    shared = re.findall(r"shared\s+\w+\s+(\w+)\s*\[", source)
    if shared:
        lines.append(f"Shared memory arrays: {', '.join(shared)}")

    # Key techniques (heuristic from comments and code patterns)
    if "barrier()" in source:
        lines.append("Uses shared memory barriers")
    if "vec4" in source or "vec2" in source:
        lines.append("Uses vectorized loads")
    if "subgroup" in source.lower():
        lines.append("Uses subgroup operations")

    # Top comment block (optimization description)
    comment_match = re.match(r"((?:\s*//.*\n)+)", source)
    if comment_match:
        comment = comment_match.group(1).strip()
        # Keep first 3 comment lines
        comment_lines = comment.split("\n")[:3]
        lines.append(
            "Description: " + " ".join(l.lstrip("/ ").strip() for l in comment_lines)
        )

    return "Techniques: " + "; ".join(lines) if lines else ""


def _summarize_reports(reports: list[dict]) -> str:
    """Condense prior analyst reports for context."""
    lines = []
    for i, report in enumerate(reports):
        champion_info = report.get("new_champion", {})
        champion_name = champion_info.get("name") if champion_info else "none"
        champion_gflops = champion_info.get("gflops", "?") if champion_info else "?"

        findings = report.get("findings", [])
        finding_strs = []
        for f in findings[:3]:  # top 3 findings
            finding_strs.append(
                f"  - {f.get('variable', '?')}: {f.get('conclusion', '?')} "
                f"(confidence: {f.get('confidence', '?')})"
            )

        lines.append(
            f"Round {i}: champion={champion_name} ({champion_gflops} GFLOP/s), "
            f"phase={report.get('phase', '?')}"
        )
        lines.extend(finding_strs)
        next_dir = report.get("next_direction", "")
        if next_dir:
            lines.append(f"  → Next: {next_dir}")

    return "\n".join(lines)
