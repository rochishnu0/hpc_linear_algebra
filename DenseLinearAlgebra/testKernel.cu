// Reduction using cooperative groups 
#include <cooperative_groups.h>
#include <iostream>
#include <cuda_runtime.h>
#include <vector>
#include <iomanip>

namespace cg = cooperative_groups;

__global__ void cooperativeGroupsExample(float* input, float* output, int n){
    cg::thread_block cta = cg::this_thread_block();
    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    int tid = cta.thread_rank();
    int idx = blockIdx.x*blockDim.x + tid;

    float myValue = (idx<n)?input[idx]:0.0f;
    
    // Step 1: Reduce within warp using shuffle
    for (int offset = 16; offset > 0; offset /= 2){
        myValue += tile32.shfl_down(myValue, offset);
    }
    
    // Step 2: Each warp's first thread writes to shared memory
    __shared__ float warp_sums[8]; // Assuming max 256 threads = 8 warps
    
    if (tile32.thread_rank() == 0) {
        warp_sums[tile32.meta_group_rank()] = myValue;
    }
    
    cta.sync(); // Synchronize all threads in block
    
    // Step 3: First warp reduces the warp sums
    if (tile32.meta_group_rank() == 0) {
        float warp_sum = warp_sums[tile32.thread_rank()];
        
        // Reduce within the first warp
        for (int offset = 16; offset > 0; offset /= 2) {
            warp_sum += tile32.shfl_down(warp_sum, offset);
        }
        
        // First thread writes the final result
        if (tile32.thread_rank() == 0) {
            output[blockIdx.x] = warp_sum;
        }
    }
}
__global__ void multiBlockReduction(float *input, float *output, int n){
    cg::grid_group grid = cg::this_grid();
    cg::thread_block block = cg:: this_thread_block();
    int tid = grid.thread_rank();
    float mySum=0.0f;
    // Each thread processes multiple multiple elements
    for(int i=tid; i< n; i+=gridDim.x*blockDim.x){
        mySum+=input[i];
    }

    // Block level reduction
    mySum = cg::reduce(block,mySum,cg::plus<float>());

    // Grid level reduction 
    if (block.thread_rank()==0){
        mySum =cg::reduce(grid, mySum, cg::plus<float>());
        if (grid.thread_rank()==0){
            output[0] = mySum;
        }   
    }

}
// Host function to run the kernel and display results
void runKernelExample() {
    const int N = 1024;  // Size of input array
    const int BLOCK_SIZE = 256;  // Threads per block
    const int NUM_BLOCKS = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;  // Number of blocks needed
    
    std::cout << "Array size: " << N << std::endl;
    std::cout << "Block size: " << BLOCK_SIZE << std::endl;
    std::cout << "Number of blocks: " << NUM_BLOCKS << std::endl;
    std::cout << std::endl;
    
    // Create input data on host
    std::vector<float> h_input(N);
    for (int i = 0; i < N; i++) {
        h_input[i] = static_cast<float>(i + 1);  // 1, 2, 3, ..., N
    }
    
    // Display first 10 elements of input array
    std::cout << "Input array (first 10 elements): ";
    for (int i = 0; i < std::min(10, N); i++) {
        std::cout << h_input[i] << " ";
    }
    std::cout << "..." << std::endl;
    
    // Allocate device memory
    float *d_input, *d_output;
    cudaMalloc(&d_input, N * sizeof(float));
    cudaMalloc(&d_output, NUM_BLOCKS * sizeof(float));
    
    // Copy input data to device
    cudaMemcpy(d_input, h_input.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    
    // Launch kernel
    cooperativeGroupsExample<<<NUM_BLOCKS, BLOCK_SIZE>>>(d_input, d_output, N);
    
    // Check for kernel launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "Kernel launch error: " << cudaGetErrorString(err) << std::endl;
        return;
    }
    
    // Copy results back to host
    std::vector<float> h_output(NUM_BLOCKS);
    cudaMemcpy(h_output.data(), d_output, NUM_BLOCKS * sizeof(float), cudaMemcpyDeviceToHost);
    
    // Display results
    std::cout << "\nBlock-wise reduction results:" << std::endl;
    std::cout << "Block\tSum" << std::endl;
    std::cout << "-----\t---" << std::endl;
    
    float total_sum = 0.0f;
    for (int i = 0; i < NUM_BLOCKS; i++) {
        int start_idx = i * BLOCK_SIZE;
        int end_idx = std::min(start_idx + BLOCK_SIZE, N);
        int elements_in_block = end_idx - start_idx;
        
        // Calculate expected sum for this block
        float expected_sum = 0.0f;
        for (int j = start_idx; j < end_idx; j++) {
            expected_sum += h_input[j];
        }
        
        std::cout << std::setw(3) << i << "\t" 
                  << std::setw(8) << std::fixed << std::setprecision(2) << h_output[i]
                  << " (expected: " << std::setw(8) << expected_sum << ")" << std::endl;
        
        total_sum += h_output[i];
    }
    
    // Calculate total expected sum
    float expected_total = 0.0f;
    for (int i = 0; i < N; i++) {
        expected_total += h_input[i];
    }
    
    std::cout << "\nTotal sum across all blocks: " << total_sum << std::endl;
    std::cout << "Expected total sum: " << expected_total << std::endl;
    std::cout << "Sum of first " << N << " natural numbers: " << (N * (N + 1)) / 2 << std::endl;
    
    // Clean up
    cudaFree(d_input);
    cudaFree(d_output);
}

int main() {
    std::cout << "CUDA Cooperative Groups Reduction Example" << std::endl;
    std::cout << "=========================================" << std::endl;
    
    runKernelExample();
    
    return 0;
}