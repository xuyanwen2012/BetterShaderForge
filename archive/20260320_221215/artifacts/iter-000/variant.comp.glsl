// Optimization: 2D Register Tiling with Shared Memory (64x64 output tile, 4x4 per thread)
// Changes: Each 16x16 workgroup computes a 64x64 output tile. Shared memory caches
//          BM×BK and BK×BN sub-tiles with +1 padding to avoid bank conflicts.
//          Each thread accumulates a 4×4 register tile, yielding high arithmetic intensity.
// Expected: ~16× fewer global memory accesses vs naive; high register reuse across the
//           inner K-loop; shared memory tiling amortizes loads across 256 threads.
#version 450

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer MatA { float A[]; };
layout(set = 0, binding = 1) readonly buffer MatB { float B[]; };
layout(set = 0, binding = 2) writeonly buffer MatC { float C[]; };

layout(push_constant) uniform PushConstants {
    uint M;  // rows of A and C
    uint N;  // cols of B and C
    uint K;  // cols of A, rows of B
};

const uint BM = 64u;   // output tile rows
const uint BN = 64u;   // output tile cols
const uint BK = 16u;   // shared-memory tile depth
const uint TM = 4u;    // register tile rows per thread
const uint TN = 4u;    // register tile cols per thread

// Shared memory: tileA = 64*17*4 = 4352 B, tileB = 16*65*4 = 4160 B, total = 8512 B
shared float tileA[BM][BK + 1u];
shared float tileB[BK][BN + 1u];

void main() {
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint threadId = ly * 16u + lx;

    uint blockRow = gl_WorkGroupID.y * BM;
    uint blockCol = gl_WorkGroupID.x * BN;

    // Per-thread accumulator (TM x TN = 4x4 = 16 registers)
    float acc[4][4];
    for (uint i = 0u; i < TM; i++)
        for (uint j = 0u; j < TN; j++)
            acc[i][j] = 0.0;

    uint numTiles = (K + BK - 1u) / BK;

    for (uint t = 0u; t < numTiles; t++) {
        uint tileStart = t * BK;

        // Cooperative load of tileA: BM*BK = 1024 elements, 256 threads => 4 each
        for (uint ld = 0u; ld < 4u; ld++) {
            uint idx = threadId + ld * 256u;
            uint aRow = idx / BK;
            uint aCol = idx - aRow * BK;
            uint gRow = blockRow + aRow;
            uint gCol = tileStart + aCol;
            tileA[aRow][aCol] = (gRow < M && gCol < K) ? A[gRow * K + gCol] : 0.0;
        }

        // Cooperative load of tileB: BK*BN = 1024 elements, 256 threads => 4 each
        for (uint ld = 0u; ld < 4u; ld++) {
            uint idx = threadId + ld * 256u;
            uint bRow = idx / BN;
            uint bCol = idx - bRow * BN;
            uint gRow = tileStart + bRow;
            uint gCol = blockCol + bCol;
            tileB[bRow][bCol] = (gRow < K && gCol < N) ? B[gRow * N + gCol] : 0.0;
        }

        barrier();

        // Each thread computes its 4x4 sub-tile from shared memory
        uint rowBase = ly * TM;
        uint colBase = lx * TN;

        for (uint k = 0u; k < BK; k++) {
            // Load 4 A values for this k
            float a0 = tileA[rowBase + 0u][k];
            float a1 = tileA[rowBase + 1u][k];
            float a2 = tileA[rowBase + 2u][k];
            float a3 = tileA[rowBase + 3u][k];

            // Load 4 B values for this k
            float b0 = tileB[k][colBase + 0u];
            float b1 = tileB[k][colBase + 1u];
            float b2 = tileB[k][colBase + 2u];
            float b3 = tileB[k][colBase + 3u];

            // Outer product accumulation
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

    // Write TM x TN results to global memory
    uint rowBase = blockRow + ly * TM;
    uint colBase = blockCol + lx * TN;

    for (uint i = 0u; i < TM; i++) {
        for (uint j = 0u; j < TN; j++) {
            uint gRow = rowBase + i;
            uint gCol = colBase + j;
            if (gRow < M && gCol < N) {
                C[gRow * N + gCol] = acc[i][j];
            }
        }
    }
}