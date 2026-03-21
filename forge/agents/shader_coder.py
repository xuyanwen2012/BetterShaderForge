"""
Shader Coder agent — generates GLSL compute shaders based on the plan,
then validates via glslangValidator. If compilation fails, feeds the
error back to the LLM for surgical repair (up to max_retries).
"""

import json
import re
from pathlib import Path

from ..llm import LLM, load_prompt
from ..validator import validate_and_compile, quick_syntax_check


def run_coder(
    llm: LLM,
    foothold: str,
    plan: dict,
    gpu_profile: dict,
    baseline_source: str,
    output_dir: str,
    config: dict,
) -> dict:
    """
    Generate a GLSL compute shader variant and validate it.

    Returns:
        {
            "ok": bool,
            "glsl_path": str,
            "spv_path": str | None,
            "source": str,
            "retries": int,
            "errors": [...],
        }
    """
    system = load_prompt("prompts/shader_coder.md")
    max_retries = config.get("execution", {}).get("max_coder_retries", 3)
    variant_name = plan.get("optimization_strategy", "variant")

    # --- Initial generation ---
    user = _build_coder_prompt(foothold, plan, gpu_profile, baseline_source)
    raw = llm.call(system, user)
    glsl_source = _extract_glsl(raw)

    glsl_path = str(Path(output_dir) / f"{variant_name}.comp.glsl")
    Path(glsl_path).write_text(glsl_source)

    # --- Validate + repair loop ---
    for attempt in range(max_retries + 1):
        # Quick heuristic check
        syntax_issues = quick_syntax_check(glsl_source)
        if syntax_issues and attempt < max_retries:
            glsl_source = _repair(
                llm, system, glsl_source, syntax_issues, plan, gpu_profile
            )
            Path(glsl_path).write_text(glsl_source)
            continue

        # Compile check
        comp = validate_and_compile(
            glsl_path,
            stage=config.get("harness", {}).get("shader_stage", "comp"),
            glslang=config.get("execution", {}).get("glslang_path", "glslangValidator"),
        )

        if comp["ok"]:
            return {
                "ok": True,
                "glsl_path": glsl_path,
                "spv_path": comp["spv_path"],
                "source": glsl_source,
                "retries": attempt,
                "errors": [],
            }

        if attempt < max_retries:
            error_msgs = [e["message"] for e in comp["errors"]]
            glsl_source = _repair(
                llm, system, glsl_source, error_msgs, plan, gpu_profile
            )
            Path(glsl_path).write_text(glsl_source)

    # All retries exhausted
    return {
        "ok": False,
        "glsl_path": glsl_path,
        "spv_path": None,
        "source": glsl_source,
        "retries": max_retries,
        "errors": comp.get("errors", []),
    }


def _build_coder_prompt(
    foothold: str,
    plan: dict,
    gpu_profile: dict,
    baseline_source: str,
) -> str:
    """Build the user prompt for initial shader generation."""
    compute = gpu_profile.get("compute", {})
    return f"""## Research goal
{foothold}

## Experiment plan
{json.dumps(plan, indent=2)}

## GPU constraints
- Device: {gpu_profile.get('device_name', 'unknown')}
- Max workgroup invocations: {compute.get('max_workgroup_invocations', 1024)}
- Max shared memory: {compute.get('max_shared_memory_bytes', 49152)} bytes
- Subgroup size: {compute.get('subgroup_size', 32)}
- Vendor: {gpu_profile.get('vendor', 'unknown')}

## Baseline shader (the current implementation to improve)
```glsl
{baseline_source}
```

Generate the optimized GLSL compute shader. Output ONLY the complete GLSL
source code in a ```glsl fenced block. Include a comment at the top
explaining what you changed and why.
"""


def _repair(
    llm: LLM,
    system: str,
    broken_source: str,
    errors: list[str],
    plan: dict,
    gpu_profile: dict,
) -> str:
    """Surgical repair: feed compilation errors back to LLM."""
    user = f"""The following GLSL shader failed to compile.

## Errors
{chr(10).join(f'- {e}' for e in errors)}

## Broken shader
```glsl
{broken_source}
```

## What this shader was trying to do
{plan.get('hypothesis', 'optimization as per plan')}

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
    # Try fenced block
    match = re.search(r"```glsl\s*\n(.*?)\n```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Try generic fenced block
    match = re.search(r"```\s*\n(.*?)\n```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Fallback: if it looks like GLSL, take the whole thing
    if "#version" in text or "layout(" in text:
        return text.strip()

    return text.strip()
