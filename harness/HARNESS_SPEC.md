# Vulkan Harness Specification

This document describes the CLI contract that ShaderForge expects from
your Vulkan compute benchmark harness. You write this in C++ once.

## CLI Interface

```bash
shader_bench --shader <path.spv> --size <N> --warmup <W> --dispatches <D> \
             --output <metrics.json> [--verify] [--renderdoc] \
             [--wpt-x X] [--wpt-y Y]
```

### Arguments

| Flag           | Type    | Description                                          |
|----------------|---------|------------------------------------------------------|
| `--shader`     | string  | Path to SPIR-V compute shader module                |
| `--size`       | int     | Matrix dimension N (computes NxN * NxN = NxN)       |
| `--warmup`     | int     | Number of warm-up dispatches (not timed)             |
| `--dispatches` | int     | Number of timed dispatches                           |
| `--output`     | string  | Path to write metrics JSON                           |
| `--wpt-x`     | int     | Work-per-thread in X (cols), default 1. For register tiling. |
| `--wpt-y`     | int     | Work-per-thread in Y (rows), default 1. For register tiling. |
| `--verify`     | flag    | Compare output against CPU reference                 |
| `--renderdoc`  | flag    | Capture one frame via RenderDoc in-app API           |

GPU profiling is handled by `tools/vkquery`, not this harness.

### `--output` metrics JSON

```json
{
  "size": 2048,
  "m": 2048,
  "n": 2048,
  "k": 2048,
  "dispatch_times_us": [145.2, 143.8, 144.1, ...],
  "mean_time_us": 144.4,
  "std_time_us": 0.7,
  "gflops": 1192.3,
  "correct": true,
  "max_error": 1.2e-5,
  "pipeline_stats": {
    "compute_invocations": 16384
  }
}
```

### GFLOP/s calculation

```bash
flops_per_dispatch = 2 * M * N * K    (multiply-add = 2 ops)
gflops = flops_per_dispatch / (mean_time_us * 1000)
```

Efficiency is computed by the Python framework using `peak_theoretical_gflops`
from `config.yaml`.

## Vulkan setup requirements

### Descriptor set layout

The harness must create this exact layout (the generated shaders expect it):

```bash
Set 0, Binding 0: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER (matrix A, read-only)
Set 0, Binding 1: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER (matrix B, read-only)
Set 0, Binding 2: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER (matrix C, write-only)
```

### Push constants

```c
struct PushConstants {
    uint32_t M;  // rows of A and C
    uint32_t N;  // cols of B and C
    uint32_t K;  // cols of A, rows of B
};
```

### Pipeline creation

Load the SPIR-V module from `--shader`, create a compute pipeline, and
read `local_size_x/y/z` from SPIR-V reflection to calculate dispatch
dimensions. The `--wpt-x` and `--wpt-y` flags account for register
tiling (each thread computing multiple output elements):

```c
block_x = local_size_x * wpt_x;  // output cols per workgroup
block_y = local_size_y * wpt_y;  // output rows per workgroup
dispatch_x = (N + block_x - 1) / block_x;
dispatch_y = (M + block_y - 1) / block_y;
dispatch_z = 1;
```

For the naive shader (1 element per thread), wpt defaults to 1 and the
formula reduces to the standard `ceil(N / local_size_x)`.

### Timing

Use `vkCmdWriteTimestamp` with `VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT`
before and after each dispatch:

```c
vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool, 2*i);
vkCmdDispatch(cmd, dispatch_x, dispatch_y, 1);
vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, 2*i+1);
```

Convert to microseconds: `(end - start) * timestampPeriod / 1000.0`

### Correctness verification

When `--verify` is set:

1. Compute C_ref = A * B on CPU (double precision for reference)
2. Read back GPU result
3. max_error = max(|C_gpu[i] - C_ref[i]| / max(1, |C_ref[i]|))
4. correct = (max_error < tolerance)

### Memory initialization

- A: fill with random floats in [-1, 1]
- B: fill with random floats in [-1, 1]  
- C: zero-initialized
- Use a fixed seed for reproducibility (e.g., seed = 42 + size)
