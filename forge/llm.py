"""
Thin LLM wrapper for ShaderForge.

Uses the Claude CLI (claude) in print mode. Assumes the user is already
logged in via Claude Max subscription.
"""

import json
import re
import subprocess
from pathlib import Path


class LLM:
    def __init__(self, config: dict):
        self.model = config.get("model", "sonnet")
        self.total_tokens = 0  # CLI doesn't report tokens; kept for interface compat

    def call(self, system: str, user: str, model: str | None = None) -> str:
        """Call Claude CLI in print mode. Returns the assistant message text."""
        model = model or self.model

        cmd = [
            "claude",
            "-p", user,
            "--model", model,
            "--system-prompt", system,
            "--max-turns", "1",
        ]

        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300,
        )

        if result.returncode != 0:
            raise RuntimeError(f"Claude CLI failed (exit {result.returncode}): {result.stderr[:500]}")

        return result.stdout.strip()

    def call_json(self, system: str, user: str) -> dict:
        """Call LLM and extract JSON from the response."""
        raw = self.call(system, user)
        return extract_json(raw)


def extract_json(text: str) -> dict:
    """Extract JSON from LLM response — handles markdown fences and preamble."""
    # Try: fenced JSON block
    match = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Try: raw JSON object in the text
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # Last resort: return as text wrapper
    return {"_raw": text, "_parse_error": True}


def load_prompt(path: str) -> str:
    """Load a system prompt from a .md file."""
    return Path(path).read_text()
