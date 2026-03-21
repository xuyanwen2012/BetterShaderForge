// Optimization: Shared memory tiling with 4x4 register blocking (thread coarsening)
// Changes: Each 16x16 workgroup (256 threads) computes a 64x64 output tile.
//          Each thread accumulates a 4x4 sub-tile in registers.
//          A and B are loaded into shared memory in BK=16-wide strips.
//          Shared arrays padded by +1 to avoid bank conflicts.
// Expected: Drastically reduces global memory traffic (32 FMAs per global load vs 1),
//           high register reuse (compute-to-shared ratio = 2:1), and good occupancy
//           at 256 threads/workgroup on Apple M4.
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

const uint BM = 64u;   // tile rows of C
const uint BN = 64u;   // tile cols of C
const uint BK = 16u;   // tile depth
const uint TM = 4u;    // per-thread rows
const uint TN = 4u;    // per-thread cols
const uint NUM_THREADS = 256u; // 16 * 16

shared float tileA[BM][BK + 1u];  // 64x17 = 4352 bytes
shared float tileB[BK][BN + 1u];  // 16x65 = 4160 bytes  (total ~8.5 KB)

void main() {
    uint lx = gl_LocalInvocationID.x;  // 0..15
    uint ly = gl_LocalInvocationID.y;  // 0..15
    uint lid = ly * 16u + lx;          // linear 0..255

    uint bx = gl_WorkGroupID.x;
    uint by = gl_WorkGroupID.y;

    uint rowBase = by * BM;
    uint colBase = bx * BN;

    // Each thread owns a TM x TN register tile
    uint threadRow = ly * TM;  // row offset within 64-row tile
    uint threadCol = lx * TN;  // col offset within 64-col tile

    float acc[4][4] = {
        {0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0}
    };

    for (uint kk = 0u; kk < K; kk += BK) {
        // --- Load tileA: BM*BK = 1024 elements, 256 threads => 4 each ---
        for (uint i = 0u; i < 4u; i++) {
            uint idx = lid + i * NUM_THREADS;
            uint tRow = idx / BK;
            uint tCol = idx - tRow * BK;
            uint gRow = rowBase + tRow;
            uint gCol = kk + tCol;
            tileA[tRow][tCol] = (gRow < M && gCol < K) ? A[gRow * K + gCol] : 0.0;
        }

        // --- Load tileB: BK*BN = 1024 elements, 256 threads => 4 each ---
        for (uint i = 0u; i < 4u; i++) {
            uint idx = lid + i * NUM_THREADS;
            uint tRow = idx / BN;
            uint tCol = idx - tRow * BN;
            uint gRow = kk + tRow;
            uint gCol = colBase + tCol;
            tileB[tRow][tCol] = (gRow < K && gCol < N) ? B[gRow * N + gCol] : 0.0;
        }

        barrier();

        // --- Accumulate TM x TN sub-tile from shared memory ---
        for (uint k = 0u; k < BK; k++) {
            float a0 = tileA[threadRow + 0u][k];
            float a1 = tileA[threadRow + 1u][k];
            float a2 = tileA[threadRow + 2u][k];
            float a3 = tileA[threadRow + 3u][k];

            float b0 = tileB[k][threadCol + 0u];
            float b1 = tileB[k][threadCol + 1u];
            float b2 = tileB[k][threadCol + 2u];
            float b3 = tileB[k][threadCol + 3u];

            acc[0][0] += a0 * b0;
            acc[0][1] += a0 * b1;
            acc[0][2] += a0 * b2;
            acc[0][3] += a0 * b3;

            acc[1][0] += a1 * b0;
            acc[1][1] += a1 * b1;
            acc[1][2] += a1 * b2;
            acc[1][3] += a1 * b3;

            acc[2][0] += a2 * b0;
            acc[2][1] += a2 * b1;
            acc[2][2] += a2 * b2;
            acc[2][3] += a2 * b3;

            acc[3][0] += a3 * b0;
            acc[3][1] += a3 * b1;
            acc[3][2] += a3 * b2;
            acc[3][3] += a3 * b3;
        }

        barrier();
    }

    // --- Write TM x TN results to global memory ---
    for (uint i = 0u; i < TM; i++) {
        uint gRow = rowBase + threadRow + i;
        if (gRow < M) {
            for (uint j = 0u; j < TN; j++) {
                uint gCol = colBase + threadCol + j;
                if (gCol < N) {
                    C[gRow * N + gCol] = acc[i][j];
                }
            }
        }
    }
}