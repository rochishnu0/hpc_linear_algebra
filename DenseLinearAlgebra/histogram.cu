#include <iostream>
#include <vector>
#include <numeric>

// For CUDA runtime API
#include <cuda_runtime.h>

/**
 * @brief CUDA kernel to compute the histogram.
 *
 * Each thread processes one element of the input array. It reads the value
 * and atomically increments the corresponding bin in the global histogram array.
 *
 * @param input Pointer to the input array on the device.
 * @param histogram Pointer to the output histogram array on the device.
 * @param N The total number of elements in the input array.
 * @param num_bins The number of bins in the histogram.
 */
__global__ void histogram_kernel(const int* input, int* histogram, int N, int num_bins) {
    // Calculate the unique global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Check if the thread ID is within the bounds of the input array
    if (idx < N) {
        // Get the value from the input array
        int value = input[idx];

        // Ensure the value is within the valid bin range [0, num_bins)
        // and atomically increment the counter for that bin.
        if (value >= 0 && value < num_bins) {
            atomicAdd(&histogram[value], 1);
        }
    }
}

template<unsigned int BinsPerBlock>
__global__ void histogram_kernel_shared(const int* input, int* histogram, int N){
    __shared__ int local_hist[BinsPerBlock];
    for(int i= threadIdx.x; i < BinsPerBlock; i+=blockDim.x){
        local_hist[i] =0;
    }
    __syncthreads();
    int idx = blockIdx.x*blockDim.x+ threadIdx.x;
    for (int i=idx; i<N; i+= blockDim.x*gridDim.x){
        int val = input[i];
        if(val>=0 && val< BinsPerBlock){
            atomicAdd(&local_hist[val], 1);
        }
    }
    __syncthreads();
    for(int i= threadIdx.x; i< BinsPerBlock; i+= blockDim.x){
        atomicAdd(&histogram[i], local_hist[i]);
    }
}

__global__ void modern_histogram256_kernel(const int* input, int N, int num_bins, int* histogram) {
    extern __shared__  int shared_hist[];  // num_bins * num_warps * sizeof(unsigned int)

    const int warp_id = threadIdx.x / 32;
    const int warp_lane = threadIdx.x % 32;
    const int num_warps = blockDim.x / 32;

    // Initialize per-warp sub-histograms to 0
    for (int b = threadIdx.x; b < num_bins * num_warps; b += blockDim.x) {
        shared_hist[b] = 0;
    }

    __syncthreads();

    // Process input data (each thread handles multiple elements)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) {
        int val = input[i];
        if (val >= 0 && val < num_bins) {
            atomicAdd(&shared_hist[warp_id * num_bins + val], 1u);
        }
    }

    __syncthreads();

    // Reduce per-warp sub-histograms to per-block
    for (int b = threadIdx.x; b < num_bins; b += blockDim.x) {
        unsigned int sum = 0;
        for (int w = 0; w < num_warps; ++w) {
            sum += shared_hist[w * num_bins + b];
        }
        atomicAdd(&histogram[b], sum);
    }
}

/**
 * @brief Computes the histogram using the original kernel for timing comparison.
 */
void solve_original(const std::vector<int>& input, int num_bins, std::vector<int>& histogram) {
    const int N = input.size();
    if (N == 0) return;

    if (histogram.size() != num_bins) {
        histogram.resize(num_bins);
    }

    int *d_input, *d_histogram;

    cudaMalloc(&d_input, N * sizeof(int));
    cudaMalloc(&d_histogram, num_bins * sizeof(int));

    cudaMemcpy(d_input, input.data(), N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_histogram, 0, num_bins * sizeof(int));

    const int block_size = 256;
    const int grid_size = (N + block_size - 1) / block_size;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    histogram_kernel<<<grid_size, block_size>>>(d_input, d_histogram, N, num_bins);
    cudaEventRecord(stop);

    cudaDeviceSynchronize();

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    cudaMemcpy(histogram.data(), d_histogram, num_bins * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_histogram);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    std::cout << "Original kernel execution time: " << milliseconds << " ms" << std::endl;
    std::cout << "Original kernel throughput: " << (N / (milliseconds / 1000.0)) / 1e6 << " million elements/second" << std::endl;
}

/**
 * @brief Computes the histogram using the modern kernel for timing comparison.
 */
void solve_modern(const std::vector<int>& input, int num_bins, std::vector<int>& histogram) {
    const int N = input.size();
    if (N == 0) return;

    if (histogram.size() != num_bins) {
        histogram.resize(num_bins);
    }

    int *d_input, *d_histogram;

    cudaMalloc(&d_input, N * sizeof(int));
    cudaMalloc(&d_histogram, num_bins * sizeof(int));

    cudaMemcpy(d_input, input.data(), N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_histogram, 0, num_bins * sizeof(int));

    const int block_size = 256;
    const int grid_size = (N + block_size - 1) / block_size;
    const int shared_mem_size = num_bins * block_size * sizeof(int);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    modern_histogram256_kernel<<<grid_size, block_size, shared_mem_size>>>(d_input, N, num_bins, d_histogram);
    cudaEventRecord(stop);

    cudaDeviceSynchronize();

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    cudaMemcpy(histogram.data(), d_histogram, num_bins * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_histogram);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    std::cout << "Modern kernel execution time: " << milliseconds << " ms" << std::endl;
    std::cout << "Modern kernel throughput: " << (N / (milliseconds / 1000.0)) / 1e6 << " million elements/second" << std::endl;
}

/**
 * @brief Computes the histogram of an array of 32-bit integers using the GPU.
 *
 * This function orchestrates the memory transfers between the host and device,
 * launches the CUDA kernel, and retrieves the result.
 *
 * @param input The host input vector of integers.
 * @param num_bins The number of bins for the histogram.
 * @param histogram The host output vector to store the resulting histogram. Its size
 * must be equal to num_bins.
 */
void solve(const std::vector<int>& input, int num_bins, std::vector<int>& histogram) {
    const int N = input.size();
    if (N == 0) return; // Handle empty input

    // Ensure the output vector has the correct size
    if (histogram.size() != num_bins) {
        histogram.resize(num_bins);
    }
    const int BinsPerBlock = 256;
    if(num_bins > BinsPerBlock){
        std::cout << "num_bins > BinsPerBlock" << std::endl;
        return;
    }


    // Pointers to device memory
    int *d_input, *d_histogram;

    // 1. Allocate memory on the GPU
    cudaMalloc(&d_input, N * sizeof(int));
    cudaMalloc(&d_histogram, num_bins * sizeof(int));

    // 2. Copy the input array from host (CPU) to device (GPU)
    cudaMemcpy(d_input, input.data(), N * sizeof(int), cudaMemcpyHostToDevice);

    // 3. Initialize the histogram array on the device with zeros
    cudaMemset(d_histogram, 0, num_bins * sizeof(int));

    // 4. Define kernel launch parameters
    const int block_size = 64; // Threads per block
    const int grid_size = (N + block_size - 1) / block_size; // Number of blocks in the grid

    // Create CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Record start event
    cudaEventRecord(start);

    // 5. Launch the kernel on the GPU
    //histogram_kernel_shared<BinsPerBlock><<<grid_size, block_size>>>(d_input, d_histogram, N);
    histogram_kernel_shared<BinsPerBlock><<<grid_size, block_size>>>(d_input, d_histogram, N);
    //modern_histogram256_kernel<<<grid_size, block_size, num_bins * block_size * sizeof(int)>>>(d_input, N, num_bins, d_histogram);
    // Record stop event
    cudaEventRecord(stop);

    // Synchronize the device to ensure the kernel has finished execution
    cudaDeviceSynchronize();

    // Calculate elapsed time
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    // 6. Copy the resulting histogram from device back to host
    cudaMemcpy(histogram.data(), d_histogram, num_bins * sizeof(int), cudaMemcpyDeviceToHost);

    // 7. Free the allocated GPU memory
    cudaFree(d_input);
    cudaFree(d_histogram);

    // Clean up timing events
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // Print timing information
    std::cout << "Shared memory kernel execution time: " << milliseconds << " ms" << std::endl;
    std::cout << "Elements processed: " << N << std::endl;
    std::cout << "Shared memory kernel throughput: " << (N / (milliseconds / 1000.0)) / 1e6 << " million elements/second" << std::endl;
}

// --- Main function for testing ---
int main() {
    // Example usage
    const int N = 100000;
    const int num_bins = 10;

    // 1. Generate sample input data on the host
    std::vector<int> input(N);
    for (int i = 0; i < N; ++i) {
        input[i] = i % num_bins; // Simple repeating pattern
    }

    // 2. Prepare the host output vectors
    std::vector<int> histogram_original(num_bins);
    std::vector<int> histogram_shared(num_bins);
    std::vector<int> histogram_modern(num_bins);

    std::cout << "=== Histogram Kernel Performance Comparison ===" << std::endl;
    std::cout << "Input size: " << N << " elements" << std::endl;
    std::cout << "Number of bins: " << num_bins << std::endl;
    std::cout << std::endl;

    // 3. Run original kernel
    std::cout << "Running original kernel..." << std::endl;
    solve_original(input, num_bins, histogram_original);

    std::cout << std::endl;

    // 4. Run shared memory kernel
    std::cout << "Running shared memory kernel..." << std::endl;
    solve(input, num_bins, histogram_shared);

    std::cout << std::endl;

    // 5. Run modern kernel
    std::cout << "Running modern kernel..." << std::endl;
    solve_modern(input, num_bins, histogram_modern);

    std::cout << std::endl;

    // 6. Compare results
    std::cout << "=== Results Comparison ===" << std::endl;
    bool results_match = true;
    for (int i = 0; i < num_bins; ++i) {
        if (histogram_original[i] != histogram_shared[i] || histogram_original[i] != histogram_modern[i]) {
            std::cout << "❌ Mismatch at bin " << i << ": Original=" << histogram_original[i] 
                      << ", Shared=" << histogram_shared[i] << ", Modern=" << histogram_modern[i] << std::endl;
            results_match = false;
        }
    }

    if (results_match) {
        std::cout << "✅ Results match between all kernels!" << std::endl;
    }

    std::cout << std::endl;
    std::cout << "=== Detailed Results ===" << std::endl;
    int total_count_original = 0;
    int total_count_shared = 0;
    int total_count_modern = 0;
    
    for (int i = 0; i < num_bins; ++i) {
        std::cout << "Bin " << i << ": Original=" << histogram_original[i] 
                  << ", Shared=" << histogram_shared[i] << ", Modern=" << histogram_modern[i] << std::endl;
        total_count_original += histogram_original[i];
        total_count_shared += histogram_shared[i];
        total_count_modern += histogram_modern[i];
    }

    std::cout << "\nVerification:" << std::endl;
    std::cout << "Total elements processed: " << N << std::endl;
    std::cout << "Original kernel total counts: " << total_count_original << std::endl;
    std::cout << "Shared kernel total counts: " << total_count_shared << std::endl;
    std::cout << "Modern kernel total counts: " << total_count_modern << std::endl;
    
    if (total_count_original == N && total_count_shared == N && total_count_modern == N) {
        std::cout << "✅ All kernels processed all elements correctly!" << std::endl;
    } else {
        std::cout << "❌ Verification failed!" << std::endl;
    }

    return 0;
}