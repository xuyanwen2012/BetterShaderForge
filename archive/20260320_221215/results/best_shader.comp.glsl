// Optimization: 2D Tiling with Shared Memory + Bank Conflict Avoidance + Register Accumulation
// Changes: Added 16x16 shared memory tiling for both A and B matrices,
//          padded shared arrays by +1 to avoid bank conflicts,
//          accumulate in registers, coalesced global memory reads.
// Expected: Dramatically reduced global memory traffic — each element loaded
//           from global memory is reused 16 times from shared memory.
//           On Apple M4, this should yield significant speedup especially
//           for large matrices (1024+).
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

const uint TILE_SIZE = 16;

// Pad by +1 to avoid shared memory bank conflicts
shared float tileA[TILE_SIZE][TILE_SIZE + 1];
shared float tileB[TILE_SIZE][TILE_SIZE + 1];

void main() {
    uint row = gl_WorkGroupID.y * TILE_SIZE + gl_LocalInvocationID.y;
    uint col = gl_WorkGroupID.x * TILE_SIZE + gl_LocalInvocationID.x;

    uint localRow = gl_LocalInvocationID.y;
    uint localCol = gl_LocalInvocationID.x;

    float sum = 0.0;

    uint numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (uint t = 0; t < numTiles; t++) {
        // Load tile of A into shared memory
        uint aCol = t * TILE_SIZE + localCol;
        if (row < M && aCol < K) {
            tileA[localRow][localCol] = A[row * K + aCol];
        } else {
            tileA[localRow][localCol] = 0.0;
        }

        // Load tile of B into shared memory
        uint bRow = t * TILE_SIZE + localRow;
        if (bRow < K && col < N) {
            tileB[localRow][localCol] = B[bRow * N + col];
        } else {
            tileB[localRow][localCol] = 0.0;
        }

        barrier();

        // Accumulate partial dot product from this tile
        for (uint k = 0; k < TILE_SIZE; k++) {
            sum += tileA[localRow][k] * tileB[k][localCol];
        }

        barrier();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}