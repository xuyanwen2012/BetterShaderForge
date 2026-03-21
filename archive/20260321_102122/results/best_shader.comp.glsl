// Optimization: 2x2 register blocking + double buffering
// Changes: Combined 2x2 register blocking (each thread computes 2x2 output elements) with
//          double-buffered shared memory (ping-pong). 16x16 workgroup covers 32x32 output tile.
//          tileA is 32x17 (32 rows, TILE_K=16 cols + 1 pad), tileB is 16x33 (TILE_K rows, 32 cols + 1 pad).
//          Prologue loads first tile into buffer 0. Main loop computes from current buffer while
//          prefetching next tile into alternate buffer. Epilogue computes final tile.
// Expected: Higher arithmetic intensity from register blocking + latency hiding from double buffering.
//           work_per_thread=[2,2] so dispatch grid should be ceil(N/32) x ceil(M/32).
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

const uint TILE_M = 32;  // output tile rows
const uint TILE_N = 32;  // output tile cols
const uint TILE_K = 16;  // inner dimension tile
const uint WPT_M = 2;    // work per thread in M
const uint WPT_N = 2;    // work per thread in N

// Double-buffered shared memory with bank-conflict padding
shared float tileA0[TILE_M][TILE_K + 1];  // 32 x 17
shared float tileB0[TILE_K][TILE_N + 1];  // 16 x 33
shared float tileA1[TILE_M][TILE_K + 1];  // 32 x 17
shared float tileB1[TILE_K][TILE_N + 1];  // 16 x 33

void main() {
    uint localRow = gl_LocalInvocationID.y;  // 0..15
    uint localCol = gl_LocalInvocationID.x;  // 0..15

    // Each workgroup covers a 32x32 output tile
    uint tileRowBase = gl_WorkGroupID.y * TILE_M;
    uint tileColBase = gl_WorkGroupID.x * TILE_N;

    // Global row/col for this thread's 2x2 block
    uint globalRow0 = tileRowBase + localRow;
    uint globalRow1 = tileRowBase + localRow + 16;
    uint globalCol0 = tileColBase + localCol;
    uint globalCol1 = tileColBase + localCol + 16;

    // 2x2 accumulators
    float sum00 = 0.0;
    float sum01 = 0.0;
    float sum10 = 0.0;
    float sum11 = 0.0;

    uint numTiles = (K + TILE_K - 1) / TILE_K;

    if (numTiles == 0) {
        if (globalRow0 < M && globalCol0 < N) C[globalRow0 * N + globalCol0] = 0.0;
        if (globalRow0 < M && globalCol1 < N) C[globalRow0 * N + globalCol1] = 0.0;
        if (globalRow1 < M && globalCol0 < N) C[globalRow1 * N + globalCol0] = 0.0;
        if (globalRow1 < M && globalCol1 < N) C[globalRow1 * N + globalCol1] = 0.0;
        return;
    }

    // --- Prologue: load first tile (t=0) into buffer 0 ---
    // tileA0: 32 rows x 16 cols, loaded by 16x16=256 threads => each thread loads 2 elements (2 rows)
    {
        uint aCol = localCol;  // col within tile K dimension
        // Row 0: thread's localRow
        uint aRow0 = globalRow0;
        tileA0[localRow][localCol] = (aRow0 < M && aCol < K) ? A[aRow0 * K + aCol] : 0.0;
        // Row 1: localRow + 16
        uint aRow1 = globalRow1;
        tileA0[localRow + 16][localCol] = (aRow1 < M && aCol < K) ? A[aRow1 * K + aCol] : 0.0;

        // tileB0: 16 rows x 32 cols, loaded by 256 threads => each thread loads 2 elements (2 cols)
        uint bRow = localRow;
        tileB0[localRow][localCol] = (bRow < K && globalCol0 < N) ? B[bRow * N + globalCol0] : 0.0;
        tileB0[localRow][localCol + 16] = (bRow < K && globalCol1 < N) ? B[bRow * N + globalCol1] : 0.0;
    }

    barrier();

    // --- Main loop: compute from current buffer, prefetch next into alternate ---
    uint current = 0;
    for (uint t = 0; t < numTiles - 1; t++) {
        uint nextK = (t + 1) * TILE_K;

        if (current == 0) {
            // Prefetch into buffer 1
            uint aCol = nextK + localCol;
            tileA1[localRow][localCol] = (globalRow0 < M && aCol < K) ? A[globalRow0 * K + aCol] : 0.0;
            tileA1[localRow + 16][localCol] = (globalRow1 < M && aCol < K) ? A[globalRow1 * K + aCol] : 0.0;

            uint bRow = nextK + localRow;
            tileB1[localRow][localCol] = (bRow < K && globalCol0 < N) ? B[bRow * N + globalCol0] : 0.0;
            tileB1[localRow][localCol + 16] = (bRow < K && globalCol1 < N) ? B[bRow * N + globalCol1] : 0.0;

            // Compute from buffer 0
            for (uint k = 0; k < TILE_K; k++) {
                float a0 = tileA0[localRow][k];
                float a1 = tileA0[localRow + 16][k];
                float b0 = tileB0[k][localCol];
                float b1 = tileB0[k][localCol + 16];
                sum00 += a0 * b0;
                sum01 += a0 * b1;
                sum10 += a1 * b0;
                sum11 += a1 * b1;
            }
        } else {
            // Prefetch into buffer 0
            uint aCol = nextK + localCol;
            tileA0[localRow][localCol] = (globalRow0 < M && aCol < K) ? A[globalRow0 * K + aCol] : 0.0;
            tileA0[localRow + 16][localCol] = (globalRow1 < M && aCol < K) ? A[globalRow1 * K + aCol] : 0.0;

            uint bRow = nextK + localRow;
            tileB0[localRow][localCol] = (bRow < K && globalCol0 < N) ? B[bRow * N + globalCol0] : 0.0;
            tileB0[localRow][localCol + 16] = (bRow < K && globalCol1 < N) ? B[bRow * N + globalCol1] : 0.0;

            // Compute from buffer 1
            for (uint k = 0; k < TILE_K; k++) {
                float a0 = tileA1[localRow][k];
                float a1 = tileA1[localRow + 16][k];
                float b0 = tileB1[k][localCol];
                float b1 = tileB1[k][localCol + 16];
                sum00 += a0 * b0;
                sum01 += a0 * b1;
                sum10 += a1 * b0;
                sum11 += a1 * b1;
            }
        }

        barrier();
        current ^= 1;
    }

    // --- Epilogue: compute from last loaded buffer ---
    if (current == 0) {
        for (uint k = 0; k < TILE_K; k++) {
            float a0 = tileA0[localRow][k];
            float a1 = tileA0[localRow + 16][k];
            float b0 = tileB0[k][localCol];
            float b1 = tileB0[k][localCol + 16];
            sum00 += a0 * b0;
            sum01 += a0 * b1;
            sum10 += a1 * b0;
            sum11 += a1 * b1;
        }
    } else {
        for (uint k = 0; k < TILE_K; k++) {
            float a0 = tileA1[localRow][k];
            float a1 = tileA1[localRow + 16][k];
            float b0 = tileB1[k][localCol];
            float b1 = tileB1[k][localCol + 16];
            sum00 += a0 * b0;
            sum01 += a0 * b1;
            sum10 += a1 * b0;
            sum11 += a1 * b1;
        }
    }

    // Write 2x2 output elements
    if (globalRow0 < M && globalCol0 < N) C[globalRow0 * N + globalCol0] = sum00;
    if (globalRow0 < M && globalCol1 < N) C[globalRow0 * N + globalCol1] = sum01;
    if (globalRow1 < M && globalCol0 < N) C[globalRow1 * N + globalCol0] = sum10;
    if (globalRow1 < M && globalCol1 < N) C[globalRow1 * N + globalCol1] = sum11;
}