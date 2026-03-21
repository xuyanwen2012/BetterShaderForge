// Optimization: 2D Tiled GEMM with shared memory + bank-conflict padding
// Changes: Each workgroup loads TILE_SIZE×TILE_SIZE tiles of A and B into
//          shared memory, then computes a partial tile of C. Each thread
//          computes a 4×1 column of output (THREAD_TILE_M=4) to increase
//          arithmetic intensity. Shared arrays are padded by +1 to avoid
//          bank conflicts.
// Expected: Dramatically reduced global memory traffic (each element loaded
//           ~K/TILE_SIZE times instead of ~K times). Higher arithmetic
//           intensity from per-thread multi-row computation. Should achieve
//           significant speedup especially at larger matrix sizes.
#version 450

// Workgroup: 16×16 = 256 threads (within 1024 limit)
// Each thread computes THREAD_TILE_M=4 rows for its column → 16×64 output tile
#define TILE_K 16
#define THREAD_TILE_M 4
#define WG_X 16
#define WG_Y 16
#define TILE_M (WG_Y * THREAD_TILE_M) // 64
#define TILE_N WG_X                    // 16

layout(local_size_x = WG_X, local_size_y = WG_Y, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer MatA { float A[]; };
layout(set = 0, binding = 1) readonly buffer MatB { float B[]; };
layout(set = 0, binding = 2) writeonly buffer MatC { float C[]; };

layout(push_constant) uniform PushConstants {
    uint M;
    uint N;
    uint K;
};

// Shared memory: tileA is 64×17 = 1088 floats, tileB is 16×17 = 272 floats
// Total: (1088 + 272) × 4 = 5440 bytes — well within 32768
shared float tileA[TILE_M][TILE_K + 1];  // padded to avoid bank conflicts
shared float tileB[TILE_K][TILE_N + 1];

void main() {
    uint lx = gl_LocalInvocationID.x;  // 0..15
    uint ly = gl_LocalInvocationID.y;  // 0..15
    uint wgx = gl_WorkGroupID.x;
    uint wgy = gl_WorkGroupID.y;

    // Global output base
    uint globalCol = wgx * TILE_N + lx;
    uint globalRowBase = wgy * TILE_M + ly * THREAD_TILE_M;

    // Accumulators — each thread computes THREAD_TILE_M results
    float acc[THREAD_TILE_M];
    for (int i = 0; i < THREAD_TILE_M; i++) {
        acc[i] = 0.0;
    }

    uint linearId = ly * WG_X + lx;  // 0..255
    uint numThreads = WG_X * WG_Y;   // 256

    // Loop over K dimension in tiles
    for (uint t = 0; t < K; t += TILE_K) {

        // Cooperatively load tileA (TILE_M × TILE_K = 64×16 = 1024 elements)
        // 256 threads → 4 loads each
        for (uint idx = linearId; idx < TILE_M * TILE_K; idx += numThreads) {
            uint r = idx / TILE_K;
            uint c = idx % TILE_K;
            uint globalR = wgy * TILE_M + r;
            uint globalC = t + c;
            tileA[r][c] = (globalR < M && globalC < K) ? A[globalR * K + globalC] : 0.0;
        }

        // Cooperatively load tileB (TILE_K × TILE_N = 16×16 = 256 elements)
        // 256 threads → 1 load each
        for (uint idx = linearId; idx < TILE_K * TILE_N; idx += numThreads) {
            uint r = idx / TILE_N;
            uint c = idx % TILE_N;
            uint globalR = t + r;
            uint globalC = wgx * TILE_N + c;
            tileB[r][c] = (globalR < K && globalC < N) ? B[globalR * N + globalC] : 0.0;
        }

        barrier();

        // Compute partial products
        for (uint k = 0; k < TILE_K; k++) {
            float bVal = tileB[k][lx];
            for (int m = 0; m < THREAD_TILE_M; m++) {
                acc[m] += tileA[ly * THREAD_TILE_M + m][k] * bVal;
            }
        }

        barrier();
    }

    // Write results
    for (int m = 0; m < THREAD_TILE_M; m++) {
        uint outRow = globalRowBase + uint(m);
        if (outRow < M && globalCol < N) {
            C[outRow * N + globalCol] = acc[m];
        }
    }
}