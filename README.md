# ShaderForge

Agentic framework for automating GPU compute shader optimization.
Uses LLM agents (via Claude CLI) to iteratively generate, benchmark, and improve
GLSL compute shaders on Vulkan — currently focused on matrix multiplication (GEMM).

## Quick Start

```bash
# 1. Generate GPU profile
just -f tools/vkquery/justfile query

# 2. Build the Vulkan harness
cd harness && cmake -B build -S . && cmake --build build && cd ..

# 3. Run
uv run shaderforge
```

## Architecture

```
                     runner.py:run()
                           │
         ┌─────────────────┼─────────────────────┐
         ▼                 ▼                      ▼
   Load config.yaml   Load foothold.md    Load gpu_profile.json
         │                 │                      │
         └─────────────────┼──────────────────────┘
                           │
                    ┌──────▼──────┐
                    │  Baseline   │  executor.py
                    │  Benchmark  │  compile naive shader → run
                    └──────┬──────┘  harness across all sizes
                           │
         ══════════════════╪══════════════════════════
         ║  ROUND LOOP  (max_rounds from config)     ║
         ═══╤══════════════╪══════════════════════════
             │             │
             │   ┌─────────▼──────────┐
             │   │ Resume check       │──── cached? skip ──►
             │   └─────────┬──────────┘
             │             │
             │   ┌─────────▼──────────┐
             │   │   1. PROPOSER      │  LLM agent
             │   │                    │
             │   │  reads:            │
             │   │   - foothold       │
             │   │   - gpu_profile    │
             │   │   - champion info  │
             │   │   - prior reports  │
             │   │   - lessons.jsonl  │
             │   │   - phase          │
             │   │                    │
             │   │  outputs:          │
             │   │   3-5 experiments  │
             │   └─────────┬──────────┘
             │             │
             │   ┌─────────▼──────────────────────┐
             │   │   2. EXPERIMENT LOOP            │
             │   │      (sequential per round)     │
             │   │                                 │
             │   │   For each experiment:          │
             │   │                                 │
             │   │   a. SHADER CODER  (LLM)        │
             │   │      champion GLSL + spec       │
             │   │      → new .comp.glsl           │
             │   │              │                  │
             │   │   b. VALIDATE + COMPILE         │
             │   │      glslangValidator → .spv    │
             │   │              │                  │
             │   │         fail? → REPAIR LOOP     │
             │   │              │   (up to 3x)     │
             │   │              │   LLM gets errs, │
             │   │              │   fixes, retry   │
             │   │              │                  │
             │   │   c. BENCHMARK                  │
             │   │      shader_bench per size      │
             │   │      → metrics.json             │
             │   │              │                  │
             │   │   d. POST-PROCESS               │
             │   │      compare vs baseline         │
             │   │      sanity checks              │
             │   │      compare vs baseline        │
             │   │      (paired t-test)            │
             │   └─────────────┬──────────────────┘
             │                 │
             │   ┌─────────────▼──────────┐
             │   │   3. ANALYST           │  LLM agent
             │   │                        │
             │   │  outputs:              │
             │   │   - ranked experiments │
             │   │   - findings           │
             │   │   - new champion?      │
             │   │   - phase transition?  │
             │   │   - stop?              │
             │   │   - next direction     │
             │   └─────────────┬──────────┘
             │                 │
             │   ┌─────────────▼──────────┐
             │   │   4. UPDATE STATE      │
             │   │   - champion shader    │
             │   │   - phase              │
             │   │   - findings           │
             │   │   - health.json        │
             │   │   - analyst_report.json│
             │   └─────────────┬──────────┘
             │                 │
             │           stop? ┼──► break
             └──── next round ◄┘

                         │
                   ┌─────▼─────┐
                   │ FINALIZE   │
                   │  results/best_shader.comp.glsl
                   │  results/summary.json
                   │  lessons.jsonl (append)
                   └───────────┘
```

## Key Data Flow

| Component | Module | LLM? | Role |
|-----------|--------|------|------|
| Config + foothold | User-written | No | Research goal + settings |
| GPU profile | `tools/vkquery` | No | Hardware capabilities (JSON) |
| Proposer | `forge/agents/proposer.py` | Yes | Designs 3-5 controlled experiments per round |
| Shader Coder | `forge/agents/coder_executor.py` | Yes | Generates GLSL, repair loop on compile failure |
| Executor | `forge/executor.py` | No | Compile (glslangValidator) + benchmark (shader_bench) |
| Analyst | `forge/agents/analyst.py` | Yes | Ranks results, extracts findings, updates champion |
| Runner | `forge/runner.py` | No | Orchestrates the round loop, handles resume |

LLM calls go through `forge/llm.py` → `claude -p` CLI with `--output-format stream-json`.

## Phases

The optimization progresses through three phases:

- **explore** — Broad search: different tile sizes, workgroup sizes, memory strategies
- **focus** — Refine the winning approach: register blocking, load strategies
- **polish** — Micro-optimizations: loop unrolling, instruction scheduling, vec4 loads

Phase transitions are decided by the Analyst based on confidence in findings.

## Project Structure

```
shaderforge/
├── foothold.md                    # Research goal (you write this)
├── config.yaml                    # LLM, harness settings, peak GFLOP/s
├── gpu_profile.json               # Auto-generated via tools/vkquery
│
├── harness/                       # Vulkan benchmark harness (C++)
│   ├── HARNESS_SPEC.md            # CLI contract
│   ├── shader_bench.cpp
│   ├── CMakeLists.txt
│   └── shaders/
│       └── matmul_naive.comp.glsl # Baseline shader
│
├── forge/                         # Python framework
│   ├── runner.py                  # Main loop + resume
│   ├── llm.py                     # Claude CLI wrapper
│   ├── validator.py               # glslangValidator + SPIR-V checks
│   ├── executor.py                # Compile → harness → parse metrics
│   ├── display.py                 # Terminal output formatting
│   └── agents/
│       ├── proposer.py            # Experiment design
│       ├── coder_executor.py      # GLSL generation + repair + benchmark
│       └── analyst.py             # Result analysis + champion selection
│
├── prompts/                       # LLM system prompts
│   ├── proposer.md
│   ├── shader_coder.md
│   └── analyst.md
│
├── tools/
│   └── vkquery/                   # GPU capability query tool
│       ├── vkquery.cpp
│       ├── CMakeLists.txt
│       └── justfile
│
├── artifacts/                     # Per-round outputs (generated)
│   └── round-NNN/
│       ├── proposal.json
│       ├── <experiment>/
│       │   ├── <experiment>.comp.glsl
│       │   ├── result.json
│       │   ├── metrics.json
│       │   └── comparison.json
│       ├── analyst_report.json    # Resume checkpoint
│       └── health.json
│
├── results/                       # Final outputs (generated)
│   ├── best_shader.comp.glsl
│   └── summary.json
│
└── lessons.jsonl                  # Cross-run learning (appended)
```

## Harness CLI

```bash
shader_bench --shader <path.spv> --size <N> \
             --warmup <W> --dispatches <D> \
             --output <metrics.json> \
             [--verify] [--renderdoc] \
             [--wpt-x X] [--wpt-y Y]
```

`--wpt-x` / `--wpt-y` specify work-per-thread for register tiling.
When a shader computes a 4x4 sub-tile per thread, pass `--wpt-x 4 --wpt-y 4`
so the harness dispatches the correct number of workgroups.

See `harness/HARNESS_SPEC.md` for full details.

## Testing Agents Independently

```bash
# Test the Proposer agent standalone
uv run python test_proposer.py

# Requires gpu_profile.json — generate with:
just -f tools/vkquery/justfile query
```

## Resume

If a run crashes mid-way, re-run the same command. Completed rounds
(those with `analyst_report.json`) are skipped automatically.

## Dependencies

- Python >= 3.12, `pyyaml`
- `glslangValidator` (Vulkan SDK)
- Claude CLI (authenticated)
- Vulkan 1.2+ GPU
