# ShaderForge — Project Handoff Document

## Who I am

I'm Ivan Xu (xuyanwen2012), a GPU compute engineer. My background is in
heterogeneous computing, compilers, and programming languages (PhD @ UCSC).
I mostly write Vulkan + GLSL shaders. My primary research focus is
**compute shader optimization** — parallel algorithms, data structures,
and specifically matmul-class kernels.

## What this project is

**ShaderForge** is a lightweight agentic framework for automating GPU
compute shader research. The workflow is:

1. I write a `foothold.md` describing my research goal
2. A **Proposer** agent reads the goal + prior results and proposes the next optimization to try
3. A **Shader Coder** agent generates a GLSL compute shader implementing that optimization
4. A **GPU Executor** (no LLM — pure tooling) compiles the GLSL, runs it on the GPU via a Vulkan harness, and captures timing metrics (GFLOP/s, efficiency)
5. A **Reporter** agent analyzes the results vs baseline and decides: ITERATE (refine), PIVOT (new direction), or DONE
6. Loop back to step 2

This is inspired by [AutoResearchClaw](https://github.com/aiming-lab/AutoResearchClaw),
a 23-stage autonomous research pipeline. I studied its architecture in depth and
extracted the patterns that matter for my use case, discarding the parts I don't need
(literature review, paper writing, citation verification, multi-agent debate).

## Key architectural decisions (learned from AutoResearchClaw)

### What I'm keeping from the Claw

1. **Hardware profile at init** — `gpu_profile.json` auto-detected via `vulkaninfo` or harness `--probe`. Contains device name, vendor, VRAM, max workgroup size, subgroup size, shared memory limit, supported extensions. Injected into every agent prompt so the LLM generates hardware-appropriate shaders.

2. **Validation before execution** — GLSL compiled with `glslangValidator` before touching the GPU. Optional SPIR-V reflection to check descriptor bindings match the harness. This is the shader equivalent of the Claw's AST validation.

3. **NaN/Inf fast-fail** — Sanity checks on metrics: zero GFLOP/s, efficiency > 105%, constant dispatch times, correctness failures. Flags them in `sanity_warnings` so the Reporter can make informed decisions.

4. **Surgical repair loop** — When shader compilation fails, the Coder agent gets the specific `glslangValidator` errors and fixes only the broken parts (up to 3 retries). Not full regeneration.

5. **Artifact versioning** — Each iteration writes to `artifacts/iter-NNN/` with plan.json, the GLSL variant, metrics.json, report.json, and health.json.

6. **`health.json` per iteration** — Wall-clock time, LLM tokens used, compile success, retry count, sanity warnings, verdict. For debugging failed runs.

7. **`lessons.jsonl` cross-run learning** — PIVOTs and sanity warnings are captured as lessons. On the next run, the last 5 lessons are injected into the Proposer prompt so it avoids known pitfalls.

### What I'm NOT keeping from the Claw

- Literature search pipeline (Stages 3-6)
- Paper writing pipeline (Stages 16-19)
- Citation verification (Stage 23)
- Multi-agent debate protocol (Innovator/Pragmatist/Contrarian personas)
- Quality gates with human approval
- MetaClaw cross-run skill system (lessons.jsonl is simpler and sufficient)
- OpenClaw/ACP bridge layer

### Key design separation

The LLM **only touches `.glsl` files**. The Vulkan harness, profiling, compilation,
and execution are all deterministic code that I write once. The LLM never writes
Vulkan C++ — it's bad at descriptor set layouts, pipeline barriers, and synchronization.
GLSL is a constrained, well-documented language where LLMs are much more reliable.

| Component | Who writes it | LLM involved? |
|-----------|--------------|---------------|
| `foothold.md` | Me | No |
| Vulkan harness (C++) | Me, once | No |
| Experiment plan | Proposer agent | Yes |
| GLSL shader variants | Shader Coder agent | Yes |
| Compilation + execution | `executor.py` | No |
| Result analysis + verdict | Reporter agent | Yes |
| Orchestrator loop | `runner.py` | No (deterministic) |

## My typical experiment workflow

1. Modify a `.comp.glsl` file (compute shader)
2. Compile with `glslangValidator`
3. Run it on matmul of different sizes (256 to 4096)
4. Measure GFLOP/s and efficiency (measured / peak theoretical)
5. Compare against baseline

## Profiling setup

I already use **Vulkan timestamp queries** and **pipeline statistics**.
The harness uses `vkCmdWriteTimestamp` before/after each dispatch to get
per-dispatch GPU time in nanoseconds.

Profiling is tiered:

- **Tier 1 (always on):** Timestamp queries → per-dispatch timing → GFLOP/s
- **Tier 2 (always on):** Pipeline statistics → compute invocation counts
- **Tier 3 (manual):** RenderDoc frame capture for deep-dive (not automated)

## Project structure

```
shaderforge/
├── foothold.md                    # Research goal (I write this)
├── config.yaml                    # LLM provider, harness settings, limits
├── gpu_profile.json               # Auto-detected GPU capabilities
│
├── harness/                       # Vulkan test rig (I write this in C++)
│   ├── HARNESS_SPEC.md            # CLI contract the harness must implement
│   ├── shaders/
│   │   └── matmul_naive.comp.glsl # Baseline naive matmul shader
│   └── build/shader_bench         # Compiled harness binary
│
├── forge/                         # The agentic framework (Python)
│   ├── runner.py                  # Main orchestrator loop
│   ├── llm.py                     # LLM API wrapper + JSON extraction
│   ├── gpu_profile.py             # GPU detection (vulkaninfo / harness --probe)
│   ├── validator.py               # glslangValidator + SPIR-V reflection
│   ├── executor.py                # Compile → run harness → parse metrics
│   └── agents/
│       ├── proposer.py            # Proposes next optimization strategy
│       ├── shader_coder.py        # Generates GLSL + repair loop
│       └── reporter.py            # Analyzes results → verdict
│
├── prompts/
│   ├── proposer.md                # System prompt for Proposer
│   ├── shader_coder.md            # System prompt for Coder (GLSL constraints)
│   └── reporter.md                # System prompt for Reporter (GPU perf analysis)
│
├── artifacts/                     # Per-iteration outputs
│   ├── iter-000/
│   │   ├── plan.json
│   │   ├── shared_mem_tiling.comp.glsl
│   │   ├── shared_mem_tiling.spv
│   │   ├── metrics.json
│   │   ├── comparison.json
│   │   ├── report.json
│   │   └── health.json
│   └── iter-001/ ...
│
├── lessons.jsonl                  # Cross-run learning
└── results/                       # Best shader + summary from final run
```

## Harness CLI contract

The Vulkan harness binary must implement this interface:

```
shader_bench --shader <path.spv> --size <N> --warmup 20 --dispatches 100 \
             --output metrics.json [--verify] [--probe] [--renderdoc]
```

**`--probe`** dumps GPU profile JSON to stdout.

**`--output`** writes metrics JSON:

```json
{
  "size": 2048,
  "m": 2048, "n": 2048, "k": 2048,
  "dispatch_times_us": [145.2, 143.8, ...],
  "mean_time_us": 144.4,
  "gflops": 1192.3,
  "efficiency": 0.924,
  "correct": true,
  "max_error": 1.2e-5,
  "pipeline_stats": { "compute_invocations": 16384 }
}
```

**GFLOP/s formula:** `(2 * M * N * K) / (mean_time_us * 1000)`

**Descriptor layout (fixed, shaders must match):**

```
set=0 binding=0: SSBO MatA (readonly)
set=0 binding=1: SSBO MatB (readonly)
set=0 binding=2: SSBO MatC (writeonly)
Push constants: { uint M, uint N, uint K }
```

## Domain-specific prompt details

### Proposer knows these optimization strategies (roughly in order of impact)

1. Tiling with shared memory
2. Register-level tiling (micro-kernels, 4x4 or 8x8 per thread)
3. Vectorized loads (vec4)
4. Workgroup size tuning (match subgroup/warp size)
5. Memory coalescing (transpose in shared memory)
6. Subgroup operations (subgroupAdd, subgroupShuffle)
7. Double buffering (overlap loads with compute)
8. Bank conflict avoidance (shared memory padding)

### Shader Coder has hard constraints

- GLSL 450, Vulkan 1.2+ target
- Must compile with `glslangValidator -V --target-env vulkan1.2`
- Descriptor bindings MUST match the fixed layout above
- No `gl_FragColor`, no `texture()`, no `out` variables
- Must declare `layout(local_size_x=..., local_size_y=..., local_size_z=1) in;`
- Shared memory must not exceed device limit
- Workgroup size must not exceed device limit

### Reporter decision rules

- Frame time delta < 5% = noise, not improvement
- Statistical significance requires p < 0.05 on paired dispatch times
- Correctness failure → always ITERATE to fix
- Efficiency > 60% of peak is excellent for GEMM
- DONE when foothold.md success criteria are met
- PIVOT if same strategy fails 2+ iterations

## What needs to be built next

All the Python framework code is already scaffolded. The remaining work is:

1. **The Vulkan C++ harness** — See `harness/HARNESS_SPEC.md` for the full spec.
   Needs: Vulkan instance/device setup, SSBO allocation, push constants,
   SPIR-V loading, timestamp queries, dispatch loop, CPU reference for verification.
   I estimate ~500-800 lines of C++ if I have existing Vulkan boilerplate.

2. **Testing the agent loop** — Run `forge/runner.py` end-to-end once the harness exists.
   May need to tune prompt templates based on the actual LLM outputs.

3. **Additional shader types beyond matmul** — The framework is matmul-focused
   right now but the architecture generalizes. Different descriptor layouts would
   need different harness configs and different Coder constraints.

4. **Optional: RenderDoc integration** — Add `--renderdoc` flag to harness using
   the RenderDoc in-app API for Tier 3 profiling on interesting iterations.

## All source files are in this repo

The complete scaffolded code is ready. Each file is documented and
self-contained. The total framework code is ~600 lines of Python.
