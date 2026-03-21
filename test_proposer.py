"""Quick test harness — run the Proposer agent standalone."""

import json
import sys
from pathlib import Path

from forge.llm import LLM
from forge.agents.proposer import run_proposer

# --- GPU profile ---
profile_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("gpu_profile.json")

if not profile_path.exists():
    print(f"ERROR: GPU profile not found: {profile_path}")
    print()
    print("Generate one with the vkquery tool:")
    print()
    print("    just -f tools/vkquery/justfile query")
    print()
    print("Or pass a path explicitly:")
    print()
    print("    python test_proposer.py /path/to/gpu_profile.json")
    sys.exit(1)

gpu_profile = json.loads(profile_path.read_text())

# --- Run ---
foothold = Path("foothold.md").read_text()
llm = LLM({"model": "sonnet", "verbose": True})

result = run_proposer(
    llm=llm,
    foothold=foothold,
    gpu_profile=gpu_profile,
    champion=None,  # no champion yet — baseline
    round_reports=[],  # no prior rounds
    lessons=[],  # no prior lessons
    round_num=0,
    phase="explore",
)

# --- Output ---
print("\n" + "=" * 60)
print("PROPOSER RESULT")
print("=" * 60)
print(json.dumps(result, indent=2))
