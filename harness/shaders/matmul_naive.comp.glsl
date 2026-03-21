// Baseline: Naive matrix multiplication
// One thread per output element, no tiling, no shared memory.
// This is intentionally unoptimized — the optimization loop will improve it.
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

void main() {
    uint row = gl_GlobalInvocationID.y;
    uint col = gl_GlobalInvocationID.x;

    if (row >= M || col >= N) return;

    float sum = 0.0;
    for (uint i = 0; i < K; i++) {
        sum += A[row * K + i] * B[i * N + col];
    }

    C[row * N + col] = sum;
}
