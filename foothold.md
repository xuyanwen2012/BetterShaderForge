# ShaderForge — Research Goal

## Goal

Optimize a GLSL compute shader for matrix multiplication (GEMM) on Vulkan.
Maximize GFLOP/s across a range of matrix sizes (256×256 to 4096×4096)
on RDNA3 (AMD Radeon 780M).

### Baseline

The baseline shader is in `harness/shaders/matmul_naive.comp.glsl`.
It uses a straightforward triple-loop with one element per invocation.

### Success criteria

- Maximize GFLOP/s across all problem sizes
- Improvement must be statistically significant (p < 0.05)
- Shader must produce correct results (max element-wise error < 1e-3)

### Constraints

- Single compute shader dispatch (no multi-pass)
- Must work on the GPU described in `gpu_profile.json`
- GLSL 450, Vulkan 1.2+
- Allowed extensions: see gpu_profile.json

---

## Directive

<!-- Change this section each run to focus the exploration. -->
<!-- Delete the contents to let the Proposer explore freely. -->

Explore freely — no specific directive for this run.

<!-- Example directives:

## Directive: Cooperative matrix vs scalar

Try implementing GEMM using VK_KHR_cooperative_matrix with the
16x16x16 float16→float32 configuration. Compare against the current
champion which does not use cooperative matrix.

See references/coop_matmul.comp.glsl for a working example to adapt.

## Directive: Double buffering at shared memory level

The current champion already tiles with shared memory. Add double
buffering: while computing on tile K, prefetch tile K+1 into a
second shared memory buffer.

Only test this ONE technique. Do not change tile size or workgroup size.

-->
