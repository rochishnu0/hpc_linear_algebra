#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <numeric> // for std::accumulate
#include <cstdlib> // for rand()

namespace cg = cooperative_groups;

#define BLOCK_SIZE 256

// Optimized multi-block reduction kernel
__global__ void multiBlockReduction(float *input, float *output, int n, float *blockSums) {
    cg::grid_group grid = cg::this_grid();
    cg::thread_block block = cg::this_thread_block();

    int tid = block.thread_rank() + blockIdx.x * blockDim.x;
    float mySum = 0.0f;

    // Each thread processes multiple elements
    for (int i = tid; i < n; i += grid.size()) {
        mySum += input[i];
    }

    // Block-level reduction
    mySum = cg::reduce(block, mySum, cg::plus<float>());

    // Store block sum (by block leader)
    if (block.thread_rank() == 0) {
        blockSums[blockIdx.x] = mySum;
    }

    // Grid-wide synchronization
    grid.sync();

    // Final reduction in block 0
    if (blockIdx.x == 0) {
        mySum = 0.0f;
        for (int i = block.thread_rank(); i < gridDim.x; i += block.size()) {
            mySum += blockSums[i];
        }
        mySum = cg::reduce(block, mySum, cg::plus<float>());
        if (block.thread_rank() == 0) {
            output[0] = mySum;
        }
    }
}

// Host function to launch the kernel cooperatively
void launchMultiBlockReduction(float *d_input, float *d_output, int n) {
    dim3 block(BLOCK_SIZE);
    dim3 grid((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    // Allocate temporary array for block sums
    float *d_blockSums;
    cudaMalloc(&d_blockSums, grid.x * sizeof(float));

    // Prepare for cooperative launch
    void *kernelArgs[] = { &d_input, &d_output, &n, &d_blockSums };
    cudaLaunchCooperativeKernel((void*)multiBlockReduction, grid, block, kernelArgs);

    cudaFree(d_blockSums);
}

int main() {
    const int n = 1 << 20; // Example: 1 million elements
    std::vector<float> h_input(n);

    // Initialize with random values (0-99)
    for (int i = 0; i < n; ++i) {
        h_input[i] = static_cast<float>(rand() % 100);
    }

    // Compute CPU sum for verification
    float cpu_sum = std::accumulate(h_input.begin(), h_input.end(), 0.0f);
    std::cout << "CPU Sum: " << cpu_sum << std::endl;

    // Allocate device memory
    float *d_input, *d_output;
    cudaMalloc(&d_input, n * sizeof(float));
    cudaMalloc(&d_output, sizeof(float));
    cudaMemcpy(d_input, h_input.data(), n * sizeof(float), cudaMemcpyHostToDevice);

    // Launch kernel
    launchMultiBlockReduction(d_input, d_output, n);

    // Copy back result
    float h_output;
    cudaMemcpy(&h_output, d_output, sizeof(float), cudaMemcpyDeviceToHost);

    // Verify
    std::cout << "GPU Sum: " << h_output << std::endl;
    if (std::abs(cpu_sum - h_output) < 1e-5) {
        std::cout << "Verification: PASS" << std::endl;
    } else {
        std::cout << "Verification: FAIL" << std::endl;
    }

    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}