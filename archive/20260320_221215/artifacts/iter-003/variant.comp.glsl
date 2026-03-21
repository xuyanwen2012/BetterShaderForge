// Optimization: 2D Tiling with Shared Memory + Bank Conflict Avoidance + Register Accumulation
// Changes: Added 32x32 shared memory tiling for both A and B matrices,
//          +1 column padding to avoid shared memory bank conflicts,
//          each thread computes one output element but loads tiles cooperatively.
// Expected: Drastically reduced global memory traffic — each element of A and B
//           is loaded once per tile instead of once per output element.
//           32x32 tiles fit in shared memory (32*33*4*2 = 8448 bytes << 32768).
//           On Apple M4, this should yield significant speedup from cache-friendly access.
#version 450

layout(local_size_x = 32, local_size_y = 32, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer MatA { float A[]; };
layout(set = 0, binding = 1) readonly buffer MatB { float B[]; };
layout(set = 0, binding = 2) writeonly buffer MatC { float C[]; };

layout(push_constant) uniform PushConstants {
    uint M;
    uint N;
    uint K;
};

const uint TILE_SIZE = 32;

shared float tileA[TILE_SIZE][TILE_SIZE + 1]; // +1 padding to avoid bank conflicts
shared float tileB[TILE_SIZE][TILE_SIZE + 1];

void main() {
    uint row = gl_WorkGroupID.y * TILE_SIZE + gl_LocalInvocationID.y;
    uint col = gl_WorkGroupID.x * TILE_SIZE + gl_LocalInvocationID.x;

    uint localRow = gl_LocalInvocationID.y;
    uint localCol = gl_LocalInvocationID.x;

    float sum = 0.0;

    uint numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (uint t = 0; t < numTiles; t++) {
        // Cooperative load of tile from A
        uint aCol = t * TILE_SIZE + localCol;
        if (row < M && aCol < K) {
            tileA[localRow][localCol] = A[row * K + aCol];
        } else {
            tileA[localRow][localCol] = 0.0;
        }

        // Cooperative load of tile from B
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