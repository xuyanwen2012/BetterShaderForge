# ShaderForge — Research Goal

## Goal

Optimize a cooperative-matrix GEMM compute shader on Vulkan, targeting
RDNA3 (AMD Radeon 780M, subgroup size 64, 16x16x16 coopmat configs).

Maximize TFLOP/s across matrix sizes (256×256 to 4096×4096).

### Baseline

The baseline shader is `harness/shaders/vk_coopmat_perf_shmem.comp`
(from NVIDIA's vk_cooperative_matrix_perf). It uses:

- Cooperative matrix (coopMatMulAdd) for the inner matmul
- Shared memory tiling with bank-conflict padding
- Global→register prefetch: loads next K-tile from global memory into
  registers while computing current tile from shared memory
- Single shared memory buffer (NOT true double buffering)

The prefetch hides global memory latency but the shared memory path is
still serialized: write registers→smem, barrier, load smem→coopmat,
compute. The barrier between write and read is a stall point.

### Success criteria

- Beat the baseline's TFLOP/s at 4096×4096
- Shader must produce correct results (exact comparison with CPU reference)

### Constraints

- Single compute shader dispatch (no multi-pass)
- Must work on the GPU described in `gpu_profile.json`
- GLSL 450, Vulkan 1.2+
- Uses VK_KHR_cooperative_matrix (16x16x16 fp16→fp32 on this GPU)

---

## Directive

Explore **true double buffering at the shared memory level** to beat
the baseline.

The baseline uses one set of shared memory arrays (Ash, Bsh). While it
prefetches the next tile from global→registers, the shared memory is
occupied by the current tile being read by coopMatLoad. The barrier
between writing and reading shared memory serializes these operations.

True double buffering uses **two sets of shared memory** (Ash0/Bsh0 and
Ash1/Bsh1). While coopMatLoad reads from buffer[current], the prefetched
data is written into buffer[1-current]. This eliminates the
write→barrier→read serialization because reads and writes target
different memory regions.

### What to try

1. **Ping-pong double buffer**: Two shared memory banks, alternate each
   K-tile iteration. Prologue loads first tile into bank 0. Main loop
   computes from bank[current] while writing prefetched data to
   bank[1-current]. Swap banks each iteration.

2. **Vary the tile sizes**: The baseline uses TILE_K as the K-step.
   Try different K-step sizes (16, 32, 64) with double buffering to
   find the sweet spot between shared memory pressure and compute overlap.

3. **Combine with the existing register prefetch**: Keep the
   global→register prefetch AND add shared memory double buffering.
   The pipeline becomes: global→registers (prefetch) | registers→smem[next]
   (write) | smem[current]→coopmat (read) | coopMatMulAdd (compute).

### Reference

The baseline shader is in `harness/shaders/vk_coopmat_perf_shmem.comp`.
Study its prefetch pattern (lines 112-136 prefetch, lines 152-164 write
to smem, lines 171-185 prefetch next, lines 188-210 compute).
