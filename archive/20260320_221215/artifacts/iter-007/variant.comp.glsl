// Optimization: 2D Tiling with Shared Memory + Bank Conflict Avoidance + Register Accumulation
// Changes: Added 32x32 shared memory tiles for A and B with +1 padding to avoid bank conflicts.
//          Each thread computes one output element but loads data cooperatively into shared memory,
//          reducing global memory accesses from O(K) to O(K/TILE_SIZE) per thread.
//          Uses register accumulation for the inner dot product.
// Expected: ~16x reduction in global memory traffic for large matrices due to tile reuse.
//           Bank conflict padding eliminates shared memory serialization on 32-bank architectures.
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

const uint TILE_SIZE = 32u;

// +1 padding to avoid shared memory bank conflicts
shared float tileA[TILE_SIZE][TILE_SIZE + 1];
shared float tileB[TILE_SIZE][TILE_SIZE + 1];

void main() {
    uint row = gl_WorkGroupID.y * TILE_SIZE + gl_LocalInvocationID.y;
    uint col = gl_WorkGroupID.x * TILE_SIZE + gl_LocalInvocationID.x;

    uint localRow = gl_LocalInvocationID.y;
    uint localCol = gl_LocalInvocationID.x;

    float sum = 0.0;

    uint numTiles = (K + TILE_SIZE - 1u) / TILE_SIZE;

    for (uint t = 0u; t < numTiles; t++) {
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
        for (uint k = 0u; k < TILE_SIZE; k++) {
            sum += tileA[localRow][k] * tileB[k][localCol];
        }

        barrier();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}