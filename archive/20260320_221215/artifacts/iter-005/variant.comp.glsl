// Optimization: 2D Tiled GEMM with shared memory + bank conflict avoidance
// Changes: Added 32x32 shared memory tiling for both A and B matrices,
//          with +1 padding to avoid shared memory bank conflicts.
//          Each thread computes one output element but loads tiles cooperatively.
// Expected: Dramatically reduced global memory traffic — each element of A and B
//           is loaded once per tile instead of once per output element.
//           For K=4096, this reduces global loads by ~128x (TILE_SIZE factor).
#version 450

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer MatA { float A[]; };
layout(set = 0, binding = 1) readonly buffer MatB { float B[]; };
layout(set = 0, binding = 2) writeonly buffer MatC { float C[]; };

layout(push_constant) uniform PushConstants {
    uint M;
    uint N;
    uint K;
};

const uint TILE_SIZE = 32u;

// +1 padding to avoid bank conflicts (32 banks, stride of 33 avoids conflicts)
shared float tileA[TILE_SIZE][TILE_SIZE + 1u];
shared float tileB[TILE_SIZE][TILE_SIZE + 1u];

void main() {
    uint row = gl_WorkGroupID.y * TILE_SIZE + gl_LocalInvocationID.y;
    uint col = gl_WorkGroupID.x * TILE_SIZE + gl_LocalInvocationID.x;

    uint ly = gl_LocalInvocationID.y;
    uint lx = gl_LocalInvocationID.x;

    // Each workgroup is 16x16 = 256 threads but tile is 32x32 = 1024 elements.
    // Each thread loads 4 elements (2x2 sub-tile) into shared memory.
    float sum0 = 0.0;
    float sum1 = 0.0;
    float sum2 = 0.0;
    float sum3 = 0.0;

    uint row0 = gl_WorkGroupID.y * TILE_SIZE + ly;
    uint row1 = gl_WorkGroupID.y * TILE_SIZE + ly + 16u;
    uint col0 = gl_WorkGroupID.x * TILE_SIZE + lx;
    uint col1 = gl_WorkGroupID.x * TILE_SIZE + lx + 16u;

    uint numTiles = (K + TILE_SIZE - 1u) / TILE_SIZE;

    for (uint t = 0u; t < numTiles; t++) {
        uint tileOffset = t * TILE_SIZE;

        // Load tileA: 4 elements per thread (2 rows x 2 cols within tile)
        uint aCol0 = tileOffset + lx;
        uint aCol1 = tileOffset + lx + 16u;

        tileA[ly][lx]          = (row0 < M && aCol0 < K) ? A[row0 * K + aCol0] : 0.0;
        tileA[ly][lx + 16u]    = (row0 < M && aCol1 < K) ? A[row0 * K + aCol1] : 0.0;
        tileA[ly + 16u][lx]    = (row1 < M && aCol0 < K) ? A[row1 * K + aCol0] : 0.0;
        tileA[ly + 16u][lx + 16u] = (row1 < M && aCol1 < K) ? A[row1 * K + aCol1] : 0.0;

        // Load tileB: 4 elements per thread
        uint bRow0 = tileOffset + ly;
        uint bRow1 = tileOffset + ly + 16u;

        tileB[ly][lx]          = (bRow0 < K && col0 < N) ? B[bRow0 * N + col0] : 0.0;
        tileB[ly][lx + 16u]    = (bRow0 < K && col1 < N) ? B[bRow0 * N + col1] : 0.0;
        tileB[ly + 16u][lx]    = (bRow1 < K && col0 < N) ? B[bRow1 * N + col0] : 0.0;
        tileB[ly + 16u][lx + 16u] = (bRow1 < K && col1 < N) ? B[bRow1 * N + col1] : 0.0;

        barrier();

        // Compute: each thread accumulates 4 output values (2x2 block)
        for (uint k = 0u; k < TILE_SIZE; k++) {
            float a0 = tileA[ly][k];
            float a1 = tileA[ly + 16u][k];
            float b0 = tileB[k][lx];
            float b1 = tileB[k][lx + 16u];

            sum0 += a0 * b0;
            sum1 += a0 * b1;
            sum2 += a1 * b0;
            sum3 += a1 * b1;
        }

        barrier();
    }

    // Write 4 output elements per thread (2x2 block)
    if (row0 < M && col0 < N) C[row0 * N + col0] = sum0;
    if (row0 < M && col1 < N) C[row0 * N + col1] = sum1;
    if (row1 < M && col0 < N) C[row1 * N + col0] = sum2;
    if (row1 < M && col1 < N) C[row1 * N + col1] = sum3;
}