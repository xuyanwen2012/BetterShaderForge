// Optimization: 2D Tiled GEMM with shared memory + bank conflict avoidance
// Changes: Added 32x32 shared memory tiling with +1 padding to avoid bank conflicts.
//          Each thread computes one output element but loads tiles cooperatively,
//          reducing global memory accesses from O(K) per thread to O(K/TILE_SIZE).
//          Uses 2x1 register tiling (each thread computes 2 output rows) to improve
//          arithmetic intensity further.
// Expected: ~8-16x reduction in global memory traffic vs naive. Should significantly
//           improve GFLOP/s especially for larger matrices on Apple M4.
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

// TILE_SIZE = 32. Each 16x16 workgroup loads a 32x32 tile (each thread loads multiple elements).
// Padding +1 to avoid shared memory bank conflicts.
const uint TILE = 32u;

shared float tileA[32][33]; // 32 * 33 * 4 = 4356 bytes
shared float tileB[32][33]; // 32 * 33 * 4 = 4356 bytes
                             // Total: 8712 bytes << 32768 limit

void main() {
    // Each thread computes 2 output elements (2 rows, 1 col) within a 32x32 output tile.
    uint lx = gl_LocalInvocationID.x; // 0..15
    uint ly = gl_LocalInvocationID.y; // 0..15

    // Output tile origin
    uint tileRow = gl_WorkGroupID.y * TILE;
    uint tileCol = gl_WorkGroupID.x * TILE;

    // Each thread computes C[row0, col0] and C[row1, col1]
    // Map 16x16 threads to 32x32 tile: each thread handles 2 rows and 2 cols worth of loads,
    // and computes a 2x2 sub-tile of output.
    uint row0 = tileRow + ly;        // first output row
    uint row1 = tileRow + ly + 16u;  // second output row
    uint col0 = tileCol + lx;        // first output col
    uint col1 = tileCol + lx + 16u;  // second output col

    float sum00 = 0.0; // (row0, col0)
    float sum01 = 0.0; // (row0, col1)
    float sum10 = 0.0; // (row1, col0)
    float sum11 = 0.0; // (row1, col1)

    uint numTiles = (K + TILE - 1u) / TILE;

    for (uint t = 0u; t < numTiles; t++) {
        uint tBase = t * TILE;

        // Each of 16x16=256 threads loads 4 elements into tileA[32][32] and tileB[32][32]
        // tileA: rows [ly, ly+16] x cols [lx, lx+16]
        uint aRow0 = tileRow + ly;
        uint aRow1 = tileRow + ly + 16u;
        uint aCol0 = tBase + lx;
        uint aCol1 = tBase + lx + 16u;

        tileA[ly][lx]        = (aRow0 < M && aCol0 < K) ? A[aRow0 * K + aCol0] : 0.0;
        tileA[ly][lx + 16u]  = (aRow0 < M && aCol1 < K) ? A[aRow0 * K + aCol1] : 0.0;
        tileA[ly + 16u][lx]       = (aRow1 < M && aCol0 < K) ? A[aRow1 * K + aCol0] : 0.0;
        tileA[ly + 16u][lx + 16u] = (aRow1 < M && aCol1 < K) ? A[aRow1 * K + aCol1] : 0.0;

        uint bRow0 = tBase + ly;
        uint bRow1 = tBase + ly + 16u;
        uint bCol0 = tileCol + lx;
        uint bCol1 = tileCol + lx + 16u;

        tileB[ly][lx]        = (bRow0 < K && bCol0 < N) ? B[bRow0 * N + bCol0] : 0.0;
        tileB[ly][lx + 16u]  = (bRow0 < K && bCol1 < N) ? B[bRow0 * N + bCol1] : 0.0;
        tileB[ly + 16u][lx]       = (bRow1 < K && bCol0 < N) ? B[bRow1 * N + bCol0] : 0.0;
        tileB[ly + 16u][lx + 16u] = (bRow1 < K && bCol1 < N) ? B[bRow1 * N + bCol1] : 0.0;

        barrier();

        // Multiply: each thread accumulates its 2x2 sub-tile
        for (uint k = 0u; k < TILE; k++) {
            float a0 = tileA[ly][k];
            float a1 = tileA[ly + 16u][k];
            float b0 = tileB[k][lx];
            float b1 = tileB[k][lx + 16u];

            sum00 += a0 * b0;
            sum01 += a0 * b1;
            sum10 += a1 * b0;
            sum11 += a1 * b1;
        }

        barrier();
    }

    // Write results with bounds checking
    if (row0 < M && col0 < N) C[row0 * N + col0] = sum00;
    if (row0 < M && col1 < N) C[row0 * N + col1] = sum01;
    if (row1 < M && col0 < N) C[row1 * N + col0] = sum10;
    if (row1 < M && col1 < N) C[row1 * N + col1] = sum11;
}