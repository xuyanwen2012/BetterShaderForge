# Vulkan Harness Specification

Benchmarking methodology matches [NVIDIA vk_cooperative_matrix_perf](https://github.com/jeffbolznv/vk_cooperative_matrix_perf):
wall-clock timing around `vkQueueSubmit` + `vkQueueWaitIdle`, separate warmup
submits, batched dispatches, small random inputs for exact correctness.

## CLI Interface

```bash
shader_bench --shader <path.spv> --size <N> --output <metrics.json> \
             [--warmup W] [--dispatches D] [--verify] [--renderdoc] \
             [--wpt-x X] [--wpt-y Y]
```

### Arguments

| Flag           | Type    | Default | Description                                          |
|----------------|---------|---------|------------------------------------------------------|
| `--shader`     | string  | —       | Path to SPIR-V compute shader module                |
| `--size`       | int     | —       | Matrix dimension N (computes NxN * NxN = NxN)       |
| `--output`     | string  | —       | Path to write metrics JSON                           |
| `--warmup`     | int     | 2       | Warmup submit+wait cycles (ramps GPU clocks)         |
| `--dispatches` | int     | 10      | Dispatches per timed batch                           |
| `--wpt-x`     | int     | 1       | Work-per-thread in X (cols). For register tiling.    |
| `--wpt-y`     | int     | 1       | Work-per-thread in Y (rows). For register tiling.    |
| `--verify`     | flag    | off     | Run single dispatch, exact correctness check         |
| `--renderdoc`  | flag    | off     | Capture one frame via RenderDoc in-app API           |

GPU profiling is handled by `tools/vkquery`, not this harness.

### `--output` metrics JSON

```json
{
  "size": 4096,
  "m": 4096,
  "n": 4096,
  "k": 4096,
  "elapsed_us": 14400,
  "repeat_count": 10,
  "gflops": 1192.30,
  "tflops": 1.192300,
  "correct": true,
  "max_error": 0.000000e+00
}
```

## Benchmarking Method

### Performance measurement

1. Record compute command buffer with D dispatches (default 10)
2. **Warmup**: submit command buffer W times (default 2), each with
   `vkQueueSubmit` + `vkQueueWaitIdle`, to ramp GPU clocks
3. **Timed run**: `std::chrono::high_resolution_clock` around a single
   `vkQueueSubmit` + `vkQueueWaitIdle` of the compute command buffer
4. **TFLOP/s**: `2 * M * N * K * repeat_count / elapsed_seconds / 1e12`

### Correctness verification

When `--verify` is set, only 1 dispatch is run:

1. **Input initialization**: small random values `((rand() & 0x3) - 1) / 2.0`
   producing {-0.5, 0.0, 0.5, 1.0} — few mantissa bits for exact comparison
2. **CPU reference**: double-precision triple-loop matmul
3. **Exact comparison**: `ref != gpu` element-wise. With small inputs and
   limited accumulation depth, fp32 results should match exactly. Any
   mismatch is reported with indices and values.
4. Seed: `srand(42 + size)` for reproducibility

## Vulkan setup requirements

### Descriptor set layout

```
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

### Dispatch dimensions

```c
block_x = local_size_x * wpt_x;  // output cols per workgroup
block_y = local_size_y * wpt_y;  // output rows per workgroup
dispatch_x = (N + block_x - 1) / block_x;
dispatch_y = (M + block_y - 1) / block_y;
dispatch_z = 1;
```

For the naive shader (1 element per thread), wpt defaults to 1.
