"""Quick test harness — run the Proposer agent standalone."""

import json
import sys
from pathlib import Path

from forge import display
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

# --- References ---
references = {}
refs_dir = Path("references")
if refs_dir.exists():
    for f in sorted(refs_dir.glob("*.comp.glsl")):
        references[f.stem] = f.read_text()

# --- Run ---
foothold = Path("foothold.md").read_text()
llm = LLM({"model": "sonnet", "verbose": True})

display.banner("Test: Proposer Agent")
display.metric("GPU", gpu_profile.get("device_name", "unknown"))
display.metric("Phase", "explore")
display.metric("Round", 0)
if references:
    display.metric("References", ", ".join(references.keys()))
display.separator()

display.phase("Proposer", "Designing experiments...")

result = run_proposer(
    llm=llm,
    foothold=foothold,
    gpu_profile=gpu_profile,
    champion=None,  # no champion yet — baseline
    round_reports=[],  # no prior rounds
    lessons=[],  # no prior lessons
    round_num=0,
    phase="explore",
    references=references,
)

# --- Output ---
display.separator()
experiments = result.get("experiments", [])
display.metric("Experiments proposed", len(experiments))
for i, exp in enumerate(experiments):
    display.metric(
        f"  [{i + 1}] {exp.get('name', '?')}",
        exp.get("variable_tested", "?"),
    )
    display.dim(f"    {exp.get('hypothesis', '')}")

display.separator()
display.cost_summary(llm.total_cost)

# Full JSON for inspection
print("\n" + json.dumps(result, indent=2))
