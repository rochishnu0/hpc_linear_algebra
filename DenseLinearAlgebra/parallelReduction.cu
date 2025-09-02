#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <numeric> // for std::accumulate
#include <cstdlib> // for rand()

// Optimized reduction kernel with shared memory, sequential addressing, initial add, and warp unrolling
#define BLOCK_SIZE 256

__global__ void reduceSum(double *input, double *output, int n) {
    __shared__ double sdata[BLOCK_SIZE];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * (BLOCK_SIZE * 2) + tid;

    // Each thread loads two elements (if possible) to halve the number of blocks
    double sum = (i < n) ? input[i] : 0.0;
    if (i + BLOCK_SIZE < n) sum += input[i + BLOCK_SIZE];
    sdata[tid] = sum;
    __syncthreads();

    // Sequential reduction in shared memory (avoids bank conflicts)
    for (unsigned int s = BLOCK_SIZE / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Unroll the last warp (no sync needed within warp)
    if (tid < 32) {
        volatile double *smem = sdata;
        smem[tid] += smem[tid + 32];
        smem[tid] += smem[tid + 16];
        smem[tid] += smem[tid + 8];
        smem[tid] += smem[tid + 4];
        smem[tid] += smem[tid + 2];
        smem[tid] += smem[tid + 1];
    }

    // Write block sum to output
    if (tid == 0) output[blockIdx.x] = sdata[0];
}

// Host function to perform multi-pass reduction until single sum
double computeSum(double *d_input, int n) {
    double *d_output;
    int num_threads = BLOCK_SIZE;
    int num_blocks = (n + (num_threads * 2) - 1) / (num_threads * 2);
    cudaMalloc(&d_output, num_blocks * sizeof(double));

    reduceSum<<<num_blocks, num_threads>>>(d_input, d_output, n);

    // Multi-pass reduction if more than one block
    while (num_blocks > 1) {
        int prev_blocks = num_blocks;
        num_blocks = (prev_blocks + (num_threads * 2) - 1) / (num_threads * 2);
        reduceSum<<<num_blocks, num_threads>>>(d_output, d_output, prev_blocks);
    }

    // Copy final result to host
    double h_sum;
    cudaMemcpy(&h_sum, d_output, sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(d_output);
    return h_sum;
}

int main() {
    const int N = 1 << 20; // Example: 1 million elements
    std::vector<double> h_input(N);

    // Initialize array with random values
    for (int i = 0; i < N; ++i) {
        h_input[i] = static_cast<double>(rand() % 100);
    }

    // Compute CPU sum for verification
    double cpu_sum = std::accumulate(h_input.begin(), h_input.end(), 0.0);
    std::cout << "CPU Sum: " << cpu_sum << std::endl;

    // Allocate device memory
    double *d_input;
    cudaMalloc(&d_input, N * sizeof(double));
    cudaMemcpy(d_input, h_input.data(), N * sizeof(double), cudaMemcpyHostToDevice);

    // Compute GPU sum
    double gpu_sum = computeSum(d_input, N);
    std::cout << "GPU Sum: " << gpu_sum << std::endl;

    // Cleanup
    cudaFree(d_input);

    // Verify
    if (std::abs(cpu_sum - gpu_sum) < 1e-10) {
        std::cout << "Difference: " << std::abs(cpu_sum - gpu_sum) << std::endl;
        std::cout << "Verification: PASS" << std::endl;
    } else {
        std::cout << "Verification: FAIL" << std::endl;
    }

    return 0;
}