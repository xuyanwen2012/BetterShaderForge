// Optimization: 2D Register Tiling with Shared Memory
// Changes: Each thread computes a 4x4 block of output elements using shared
//   memory tiles. Workgroup (16x16=256 threads) computes a 64x64 output tile.
//   Shared arrays padded by +1 to avoid bank conflicts. K-dimension tiled
//   with TILE_K=16 to maximize data reuse from shared memory.
// Expected: ~16x arithmetic intensity improvement over naive. Each global
//   memory load is reused across 64 threads (shared mem) and 4 registers,
//   drastically reducing memory bandwidth pressure on Apple M4.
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

// Tile dimensions
const uint TILE_M = 64u;  // output tile rows per workgroup
const uint TILE_N = 64u;  // output tile cols per workgroup
const uint TILE_K = 16u;  // shared memory tile along K
const uint TM = 4u;       // rows per thread
const uint TN = 4u;       // cols per thread

// Padded shared memory to avoid bank conflicts
shared float tileA[TILE_M][TILE_K + 1u];
shared float tileB[TILE_K][TILE_N + 1u];

void main() {
    uint lx = gl_LocalInvocationID.x;  // 0..15
    uint ly = gl_LocalInvocationID.y;  // 0..15

    // Top-left corner of this workgroup's output tile
    uint wgBaseRow = gl_WorkGroupID.y * TILE_M;
    uint wgBaseCol = gl_WorkGroupID.x * TILE_N;

    // Each thread accumulates a TM x TN sub-tile of results
    float acc[TM][TN];
    for (uint i = 0u; i < TM; i++) {
        for (uint j = 0u; j < TN; j++) {
            acc[i][j] = 0.0;
        }
    }

    uint numTiles = (K + TILE_K - 1u) / TILE_K;
    uint threadId = ly * 16u + lx;  // 0..255

    for (uint t = 0u; t < numTiles; t++) {
        uint kBase = t * TILE_K;

        // Cooperative load of tileA [TILE_M x TILE_K] = 64x16 = 1024 elements
        // 256 threads, so 4 elements each
        for (uint idx = threadId; idx < TILE_M * TILE_K; idx += 256u) {
            uint r = idx / TILE_K;
            uint c = idx - r * TILE_K;
            uint globalRow = wgBaseRow + r;
            uint globalCol = kBase + c;
            float val = 0.0;
            if (globalRow < M && globalCol < K) {
                val = A[globalRow * K + globalCol];
            }
            tileA[r][c] = val;
        }

        // Cooperative load of tileB [TILE_K x TILE_N] = 16x64 = 1024 elements
        // 256 threads, so 4 elements each
        for (uint idx = threadId; idx < TILE_K * TILE_N; idx += 256u) {
            uint r = idx / TILE_N;
            uint c = idx - r * TILE_N;
            uint globalRow = kBase + r;
            uint globalCol = wgBaseCol + c;
            float val = 0.0;
            if (globalRow < K && globalCol < N) {
                val = B[globalRow * N + globalCol];
            }
            tileB[r][c] = val;
        }

        barrier();

        // Compute: each thread handles TM x TN output elements
        // Thread (lx, ly) handles rows [ly*TM .. ly*TM+TM-1] and
        // cols [lx*TN .. lx*TN+TN-1] within the workgroup tile
        for (uint kk = 0u; kk < TILE_K; kk++) {
            // Load A values for this thread's rows
            float a0 = tileA[ly * TM + 0u][kk];
            float a1 = tileA[ly * TM + 1u][kk];
            float a2 = tileA[ly * TM + 2u][kk];
            float a3 = tileA[ly * TM + 3u][kk];

            // Load B values for this thread's cols
            float b0 = tileB[kk][lx * TN + 0u];
            float b1 = tileB[kk][lx * TN + 1u];
            float b2 = tileB[kk][lx * TN + 2u];
            float b3 = tileB[kk][lx * TN + 3u];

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

    // Write results to global memory
    for (uint i = 0u; i < TM; i++) {
        for (uint j = 0u; j < TN; j++) {
            uint globalRow = wgBaseRow + ly * TM + i;
            uint globalCol = wgBaseCol + lx * TN + j;
            if (globalRow < M && globalCol < N) {
                C[globalRow * N + globalCol] = acc[i][j];
            }
        }
    }
}