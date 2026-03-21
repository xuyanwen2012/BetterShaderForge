"""
GLSL validation pipeline for ShaderForge.

1. Compile GLSL -> SPIR-V via glslangValidator
2. (Optional) Run spirv-reflect to check descriptor bindings
3. Return errors in a structured format for the repair loop
"""

import subprocess
import json
import re
import shutil
from pathlib import Path


def validate_and_compile(
    glsl_path: str,
    stage: str = "comp",
    output_spv: str | None = None,
    glslang: str = "glslangValidator",
    expected_bindings: dict | None = None,
) -> dict:
    """
    Validate a GLSL shader and compile to SPIR-V.

    Returns:
        {
            "ok": bool,
            "spv_path": str | None,
            "errors": [{"line": int, "message": str}, ...],
            "raw_stderr": str,
        }
    """
    glsl = Path(glsl_path)
    if not glsl.exists():
        return {
            "ok": False,
            "spv_path": None,
            "errors": [{"line": 0, "message": f"File not found: {glsl_path}"}],
            "raw_stderr": "",
        }

    if output_spv is None:
        output_spv = str(glsl.with_suffix(".spv"))

    # --- Step 1: Compile ---
    cmd = [glslang, "-V", "-S", stage, "-o", output_spv, str(glsl)]

    # Add target environment for Vulkan 1.2+
    cmd.extend(["--target-env", "vulkan1.2"])

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except FileNotFoundError:
        return {
            "ok": False,
            "spv_path": None,
            "errors": [
                {
                    "line": 0,
                    "message": f"glslangValidator not found at '{glslang}'. Install it or set glslang_path in config.yaml",
                }
            ],
            "raw_stderr": "",
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "spv_path": None,
            "errors": [{"line": 0, "message": "glslangValidator timed out (15s)"}],
            "raw_stderr": "",
        }

    if result.returncode != 0:
        errors = _parse_glslang_errors(result.stderr + result.stdout)
        return {
            "ok": False,
            "spv_path": None,
            "errors": errors,
            "raw_stderr": result.stderr,
        }

    # --- Step 2: Optional binding reflection ---
    if expected_bindings and shutil.which("spirv-reflect"):
        binding_errors = _check_bindings(output_spv, expected_bindings)
        if binding_errors:
            return {
                "ok": False,
                "spv_path": output_spv,
                "errors": binding_errors,
                "raw_stderr": "",
            }

    return {"ok": True, "spv_path": output_spv, "errors": [], "raw_stderr": ""}


def _parse_glslang_errors(output: str) -> list[dict]:
    """Parse glslangValidator error output into structured errors."""
    errors = []
    # Pattern: ERROR: filename:line: 'token' : message
    pattern = re.compile(r"ERROR:\s*\S*?:(\d+):\s*(.+)")
    for match in pattern.finditer(output):
        errors.append({"line": int(match.group(1)), "message": match.group(2).strip()})

    # If no structured errors found, return the raw output
    if not errors and output.strip():
        errors.append({"line": 0, "message": output.strip()[:500]})

    return errors


def _check_bindings(spv_path: str, expected: dict) -> list[dict]:
    """Check SPIR-V descriptor bindings against expected layout."""
    try:
        result = subprocess.run(
            ["spirv-reflect", "-j", spv_path],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return []  # Don't fail hard — reflection is a nice-to-have

        reflect = json.loads(result.stdout)
        errors = []

        # Check descriptor bindings exist
        actual_bindings = set()
        for dset in reflect.get("descriptor_sets", []):
            for binding in dset.get("bindings", []):
                key = f"set={dset['set']},binding={binding['binding']}"
                actual_bindings.add(key)

        for expected_key in expected.get("required_bindings", []):
            if expected_key not in actual_bindings:
                errors.append(
                    {
                        "line": 0,
                        "message": f"Missing descriptor binding: {expected_key}",
                    }
                )

        return errors
    except (json.JSONDecodeError, subprocess.TimeoutExpired, KeyError):
        return []


def quick_syntax_check(glsl_source: str) -> list[str]:
    """Fast heuristic checks before invoking glslangValidator."""
    issues = []

    if "void main()" not in glsl_source and "void main(void)" not in glsl_source:
        issues.append("Missing main() entry point")

    if "layout(local_size" not in glsl_source:
        issues.append("Missing layout(local_size_x=...) declaration for compute shader")

    # Check for common LLM mistakes
    if "gl_FragColor" in glsl_source:
        issues.append(
            "gl_FragColor used in compute shader — this is a fragment shader builtin"
        )

    if "texture(" in glsl_source and "sampler" not in glsl_source:
        issues.append("texture() call without sampler declaration")

    return issues
