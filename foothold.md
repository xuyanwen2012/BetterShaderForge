# ShaderForge — Research Goal

## Objective

Optimize a GLSL compute shader for matrix multiplication (GEMM) on Vulkan.
Explore tiling strategies, shared memory usage, and vectorized loads to
maximize GFLOP/s across a range of matrix sizes (256×256 to 4096×4096).

## Baseline

The baseline shader is in `harness/shaders/matmul_naive.comp.glsl`.
It uses a straightforward triple-loop with one element per invocation.

## Success criteria

- Achieve ≥ 50% of peak theoretical GFLOP/s on the target GPU
- Improvement must be statistically significant (p < 0.05)
- Shader must produce correct results (max element-wise error < 1e-3)

## Constraints

- Single compute shader dispatch (no multi-pass)
- Must work on the GPU described in `gpu_profile.json`
- GLSL 450, Vulkan 1.2+
- Allowed extensions: see gpu_profile.json supported_extensions

## Problem sizes to benchmark

[256, 512, 1024, 2048, 4096]

## What I care about

- GFLOP/s at each problem size
- Efficiency = measured_GFLOPS / peak_theoretical_GFLOPS
- Memory bandwidth utilization (optional, if harness supports it)
