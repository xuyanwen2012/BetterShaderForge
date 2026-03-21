"""
Coder+Executor — generates a GLSL shader from an experiment spec,
compiles it, benchmarks it, and returns the full result.

If compilation fails, it retries with error feedback (up to max_retries).
This merges what was previously two separate steps (Coder → Executor)
into a single unit of work with a tight feedback loop.
"""

import json
import re
from pathlib import Path

from ..llm import LLM, load_prompt
from ..validator import validate_and_compile, quick_syntax_check
from ..executor import execute_variant, compare_vs_baseline


def run_experiment(
    llm: LLM,
    foothold: str,
    experiment: dict,
    gpu_profile: dict,
    champion_source: str,
    output_dir: str,
    config: dict,
    baseline_results: list[dict],
    references: dict[str, str] | None = None,
) -> dict:
    """
    Implement one experiment: code → compile → benchmark → compare.

    Args:
        experiment: single experiment spec from the Proposer
        champion_source: GLSL source of the current champion shader
        baseline_results: baseline benchmark data for comparison

    Returns:
        {
            "experiment": dict,       # the experiment spec
            "compile_ok": bool,
            "shader_source": str,
            "glsl_path": str,
            "retries": int,
            "metrics": dict | None,   # RunResult.to_dict()
            "comparison": dict | None,  # vs baseline
            "errors": list,
        }
    """
    system = load_prompt("prompts/shader_coder.md")
    max_retries = config.get("execution", {}).get("max_coder_retries", 3)
    exp_name = experiment.get("name", "variant")

    # --- Generate shader ---
    user = _build_prompt(foothold, experiment, gpu_profile, champion_source, references)
    raw = llm.call(system, user)
    glsl_source = _extract_glsl(raw)

    glsl_path = str(Path(output_dir) / f"{exp_name}.comp.glsl")
    Path(glsl_path).write_text(glsl_source)

    # --- Compile + repair loop ---
    comp = None
    retries_used = 0
    for attempt in range(max_retries + 1):
        syntax_issues = quick_syntax_check(glsl_source)
        if syntax_issues and attempt < max_retries:
            retries_used += 1
            glsl_source = _repair(
                llm, system, glsl_source, syntax_issues, experiment, gpu_profile
            )
            Path(glsl_path).write_text(glsl_source)
            continue

        comp = validate_and_compile(
            glsl_path,
            stage=config.get("harness", {}).get("shader_stage", "comp"),
            glslang=config.get("execution", {}).get("glslang_path", "glslangValidator"),
        )

        if comp["ok"]:
            break

        if attempt < max_retries:
            retries_used += 1
            error_msgs = [e["message"] for e in comp["errors"]]
            glsl_source = _repair(
                llm, system, glsl_source, error_msgs, experiment, gpu_profile
            )
            Path(glsl_path).write_text(glsl_source)

    if not comp or not comp["ok"]:
        return {
            "experiment": experiment,
            "compile_ok": False,
            "shader_source": glsl_source,
            "glsl_path": glsl_path,
            "retries": retries_used,
            "metrics": None,
            "comparison": None,
            "errors": comp.get("errors", []) if comp else [],
        }

    # --- Benchmark ---
    # Extract work-per-thread from experiment spec for register tiling
    wpt = experiment.get("work_per_thread", [1, 1])
    run_result = execute_variant(
        glsl_path, exp_name, config, work_per_thread=tuple(wpt)
    )

    # --- Compare vs baseline ---
    comparison = compare_vs_baseline(run_result.size_results, baseline_results)

    return {
        "experiment": experiment,
        "compile_ok": True,
        "shader_source": glsl_source,
        "glsl_path": glsl_path,
        "retries": retries_used,
        "metrics": run_result.to_dict(),
        "comparison": comparison,
        "errors": [],
    }


def _build_prompt(
    foothold: str,
    experiment: dict,
    gpu_profile: dict,
    champion_source: str,
    references: dict[str, str] | None = None,
) -> str:
    """Build the user prompt for shader generation."""
    compute = gpu_profile.get("compute", {})
    parts = [
        f"""## Research goal
{foothold}

## Experiment to implement
{json.dumps(experiment, indent=2)}

## GPU constraints
- Device: {gpu_profile.get('device_name', 'unknown')}
- Max workgroup invocations: {compute.get('max_workgroup_invocations', 1024)}
- Max shared memory: {compute.get('max_shared_memory_bytes', 49152)} bytes
- Subgroup size: {compute.get('subgroup_size', 32)}
- Vendor: {gpu_profile.get('vendor', 'unknown')}

## Champion shader (current best — use as starting point)
```glsl
{champion_source}
```""",
    ]

    if references:
        ref_parts = []
        for name, source in references.items():
            ref_parts.append(f"### {name}\n```glsl\n{source}\n```")
        parts.append(
            "\n## Reference implementations (learn from these, adapt to our descriptor layout)\n"
            + "\n".join(ref_parts)
        )

    parts.append(
        "\nImplement the experiment described above by modifying the champion shader.\n"
        "Change ONLY what the experiment specifies. Keep everything else the same.\n"
        "Output ONLY the complete GLSL source code in a ```glsl fenced block.\n"
        "Include a comment at the top explaining what you changed and why."
    )

    return "\n".join(parts)


def _repair(
    llm: LLM,
    system: str,
    broken_source: str,
    errors: list[str],
    experiment: dict,
    gpu_profile: dict,
) -> str:
    """Feed compilation errors back to LLM for repair."""
    user = f"""The following GLSL shader failed to compile.

## Errors
{chr(10).join(f'- {e}' for e in errors)}

## Broken shader
```glsl
{broken_source}
```

## What this shader was trying to do
{experiment.get('hypothesis', 'optimization as per experiment spec')}

## GPU constraints
- Max shared memory: {gpu_profile.get('compute', {}).get('max_shared_memory_bytes', 49152)} bytes
- Max workgroup invocations: {gpu_profile.get('compute', {}).get('max_workgroup_invocations', 1024)}

Fix ONLY the broken parts. Do not rewrite unrelated code.
Output the complete fixed GLSL source in a ```glsl fenced block.
"""
    raw = llm.call(system, user)
    return _extract_glsl(raw)


def _extract_glsl(text: str) -> str:
    """Extract GLSL source from LLM response."""
    match = re.search(r"```glsl\s*\n(.*?)\n```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    match = re.search(r"```\s*\n(.*?)\n```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    if "#version" in text or "layout(" in text:
        return text.strip()

    return text.strip()
