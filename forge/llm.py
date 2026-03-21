"""
Thin LLM wrapper for ShaderForge.

Uses the Claude CLI (claude) with stream-json output for real-time
visibility. Assumes the user is already logged in via Claude Max.
"""

import json
import re
import subprocess
from pathlib import Path

from . import display


class LLM:
    def __init__(self, config: dict):
        self.model = config.get("model", "sonnet")
        self.total_cost = 0.0
        self.total_tokens = 0  # kept for interface compat
        self.verbose = config.get("verbose", True)

    def call(self, system: str, user: str, model: str | None = None) -> str:
        """Call Claude CLI with streaming output. Returns the assistant message text."""
        model = model or self.model

        cmd = [
            "claude",
            "-p",
            "-",
            "--model",
            model,
            "--system-prompt",
            system,
            "--max-turns",
            "50",
            "--output-format",
            "stream-json",
            "--verbose",
        ]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        proc.stdin.write(user)
        proc.stdin.close()

        result_text = ""

        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            event_type = event.get("type")

            if event_type == "assistant":
                message = event.get("message", {})
                for block in message.get("content", []):
                    if block.get("type") == "text":
                        text = block.get("text", "")
                        if text:
                            result_text = text
                            if self.verbose:
                                display.llm_text(text)

            elif event_type == "result":
                cost = event.get("total_cost_usd", 0)
                self.total_cost += cost
                duration_ms = event.get("duration_ms", 0)
                if self.verbose:
                    display.dim(f"(${cost:.4f}, {duration_ms / 1000:.1f}s)")

        proc.wait()

        if proc.returncode != 0:
            stderr_text = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(
                f"Claude CLI failed (exit {proc.returncode}): {stderr_text[:500]}"
            )

        return result_text.strip()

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
