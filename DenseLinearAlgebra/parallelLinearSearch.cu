#include <iostream>
#include <cuda_runtime.h>
#include <chrono>

__global__ void parallelLinearSearch(int *arr, int n, int *found_index, int target){
    int tid=threadIdx.x;
    int idx=blockIdx.x*blockDim.x+tid;
    if(idx<n){
        if(arr[idx]==target){
            atomicMin(found_index, idx);
        }
    }
}
__global__ void parallel_linear_search_optimized(int *arr, int n, int *found_index, int target, int elements_per_thread){
    int thread_id = threadIdx.x;
    int block_start = blockIdx.x * blockDim.x * elements_per_thread;
    int global_idx = block_start + thread_id;
    
    int local_min = INT_MAX;
    
    // Each thread processes multiple elements
    for (int i = 0; i < elements_per_thread; i++) {
        int idx = global_idx + i * blockDim.x;
        if (idx < n && arr[idx] == target) {
            local_min = min(local_min, idx);
        }
    }
    
    // Use shared memory for block-level reduction
    __shared__ int shared_min[256];
    shared_min[thread_id] = local_min;
    __syncthreads();
    
    // Parallel reduction to find minimum in block
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (thread_id < offset) {
            shared_min[thread_id] = min(shared_min[thread_id], shared_min[thread_id + offset]);
        }
        __syncthreads();
    }
    
    // Only thread 0 in each block updates the global result
    if (thread_id == 0 && shared_min[0] != INT_MAX) {
        atomicMin(found_index, shared_min[0]);
    }
}

__global__ void parallel_linear_search_vectorized(int4 *arr, int n, int *found_index, int target){
    int thread_id = threadIdx.x;
    int block_start = blockIdx.x * blockDim.x;
    int global_idx = block_start + thread_id;
    
    int local_min = INT_MAX;
    
    // Each thread processes int4 elements (4 integers at once)
    for (int i = 0; i < 4; i++) { // Process 4 int4 elements per thread
        int idx = global_idx + i * blockDim.x;
        if (idx < n/4) { // n/4 because we're loading int4
            int4 data = arr[idx];
            
            // Check all 4 elements in the int4
            if (data.x == target) {
                local_min = min(local_min, idx * 4 + 0);
            }
            if (data.y == target) {
                local_min = min(local_min, idx * 4 + 1);
            }
            if (data.z == target) {
                local_min = min(local_min, idx * 4 + 2);
            }
            if (data.w == target) {
                local_min = min(local_min, idx * 4 + 3);
            }
        }
    }
    
    // Use shared memory for block-level reduction
    __shared__ int shared_min[256];
    shared_min[thread_id] = local_min;
    __syncthreads();
    
    // Parallel reduction to find minimum in block
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (thread_id < offset) {
            shared_min[thread_id] = min(shared_min[thread_id], shared_min[thread_id + offset]);
        }
        __syncthreads();
    }
    
    // Only thread 0 in each block updates the global result
    if (thread_id == 0 && shared_min[0] != INT_MAX) {
        atomicMin(found_index, shared_min[0]);
    }
}
int main(){
    int n=1<<28;
    // generate random array
    int *h_arr=new int[n];
    for(int i=0;i<n;i++){
        h_arr[i]=rand()%100;
    }
    int index = rand()%n;
    int target= h_arr[index];
    
    // Make target unique by setting it to a value not in the array
    target = 1000; // Use a value outside the range [0,99]
    h_arr[index] = target; // Set the target at the specific index
    
    int *d_arr, *dev_found_index;
    cudaMalloc(&d_arr, n*sizeof(int));
    cudaMalloc(&dev_found_index, sizeof(int));
    int host_found_index=INT_MAX;
    cudaMemcpy(d_arr, h_arr, n*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dev_found_index, &host_found_index, sizeof(int), cudaMemcpyHostToDevice);

    // Allocate vectorized data (int4)
    int4 *d_arr_vectorized;
    cudaMalloc(&d_arr_vectorized, n*sizeof(int));
    cudaMemcpy(d_arr_vectorized, h_arr, n*sizeof(int), cudaMemcpyHostToDevice);

    int threads_per_block=256;
    int blocks_per_grid=(n+threads_per_block-1)/threads_per_block;
    
    // Run unoptimized kernel multiple times
    const int num_runs = 30;
    double total_time_unoptimized = 0.0;
    
    std::cout << "Running unoptimized kernel " << num_runs << " times..." << std::endl;
    for(int run = 0; run < num_runs; run++) {
        // Reset found_index
        host_found_index = INT_MAX;
        cudaMemcpy(dev_found_index, &host_found_index, sizeof(int), cudaMemcpyHostToDevice);
        
        auto start = std::chrono::high_resolution_clock::now();
        parallelLinearSearch<<<blocks_per_grid, threads_per_block>>>(d_arr, n, dev_found_index, target);
        cudaDeviceSynchronize(); // Ensure kernel completion
        auto stop = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
        double time_ms = duration.count() / 1000.0;
        total_time_unoptimized += time_ms;
        
        std::cout << "Run " << (run+1) << ": " << time_ms << "ms" << std::endl;
    }
    
    double avg_time_unoptimized = total_time_unoptimized / num_runs;
    std::cout << "Average time for unoptimized kernel: " << avg_time_unoptimized << "ms" << std::endl;
    
    // Get final result from unoptimized kernel
    cudaMemcpy(&host_found_index, dev_found_index, sizeof(int), cudaMemcpyDeviceToHost);
    std::cout << "Found index: " << host_found_index << std::endl;
    std::cout << "Index true: " << index << std::endl;
    
    // Reset found_index for the optimized kernel
    host_found_index = INT_MAX;
    cudaMemcpy(dev_found_index, &host_found_index, sizeof(int), cudaMemcpyHostToDevice);
    
    int elements_per_thread=16;
    int blocks_per_grid_optimized=(n+threads_per_block*elements_per_thread-1)/(threads_per_block*elements_per_thread);
    
    std::cout << "\nUnoptimized grid: " << blocks_per_grid << " blocks, " << threads_per_block << " threads" << std::endl;
    std::cout << "Optimized grid: " << blocks_per_grid_optimized << " blocks, " << threads_per_block << " threads, " << elements_per_thread << " elements per thread" << std::endl;
    
    // Run optimized kernel multiple times
    double total_time_optimized = 0.0;
    
    std::cout << "\nRunning optimized kernel " << num_runs << " times..." << std::endl;
    for(int run = 0; run < num_runs; run++) {
        // Reset found_index
        host_found_index = INT_MAX;
        cudaMemcpy(dev_found_index, &host_found_index, sizeof(int), cudaMemcpyHostToDevice);
        
        auto start = std::chrono::high_resolution_clock::now();
        parallel_linear_search_optimized<<<blocks_per_grid_optimized, threads_per_block>>>(d_arr, n, dev_found_index, target, elements_per_thread);
        cudaDeviceSynchronize(); // Ensure kernel completion
        auto stop = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
        double time_ms = duration.count() / 1000.0;
        total_time_optimized += time_ms;
        
        std::cout << "Run " << (run+1) << ": " << time_ms << "ms" << std::endl;
    }
    
    double avg_time_optimized = total_time_optimized / num_runs;
    std::cout << "Average time for optimized kernel: " << avg_time_optimized << "ms" << std::endl;
    
    // Get final result from optimized kernel
    cudaMemcpy(&host_found_index, dev_found_index, sizeof(int), cudaMemcpyDeviceToHost);
    std::cout << "Found index: " << host_found_index << std::endl;
    std::cout << "Index true: " << index << std::endl;
    
    // Calculate speedup
    double speedup = avg_time_unoptimized / avg_time_optimized;
    std::cout << "\nPerformance Summary:" << std::endl;
    std::cout << "Unoptimized average: " << avg_time_unoptimized << "ms" << std::endl;
    std::cout << "Optimized average: " << avg_time_optimized << "ms" << std::endl;
    std::cout << "Speedup: " << speedup << "x" << std::endl;
    
    // Test vectorized kernel
    std::cout << "\n" << std::string(50, '=') << std::endl;
    std::cout << "VECTORIZED KERNEL TESTING" << std::endl;
    std::cout << std::string(50, '=') << std::endl;
    
    // Reset found_index for the vectorized kernel
    host_found_index = INT_MAX;
    cudaMemcpy(dev_found_index, &host_found_index, sizeof(int), cudaMemcpyHostToDevice);
    
    int blocks_per_grid_vectorized = (n/4 + threads_per_block - 1) / threads_per_block;
    std::cout << "Vectorized grid: " << blocks_per_grid_vectorized << " blocks, " << threads_per_block << " threads" << std::endl;
    
    // Run vectorized kernel multiple times
    double total_time_vectorized = 0.0;
    
    std::cout << "\nRunning vectorized kernel " << num_runs << " times..." << std::endl;
    for(int run = 0; run < num_runs; run++) {
        // Reset found_index
        host_found_index = INT_MAX;
        cudaMemcpy(dev_found_index, &host_found_index, sizeof(int), cudaMemcpyHostToDevice);
        
        auto start = std::chrono::high_resolution_clock::now();
        parallel_linear_search_vectorized<<<blocks_per_grid_vectorized, threads_per_block>>>(d_arr_vectorized, n, dev_found_index, target);
        cudaDeviceSynchronize(); // Ensure kernel completion
        auto stop = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
        double time_ms = duration.count() / 1000.0;
        total_time_vectorized += time_ms;
        
        std::cout << "Run " << (run+1) << ": " << time_ms << "ms" << std::endl;
    }
    
    double avg_time_vectorized = total_time_vectorized / num_runs;
    std::cout << "Average time for vectorized kernel: " << avg_time_vectorized << "ms" << std::endl;
    
    // Get final result from vectorized kernel
    cudaMemcpy(&host_found_index, dev_found_index, sizeof(int), cudaMemcpyDeviceToHost);
    std::cout << "Found index: " << host_found_index << std::endl;
    std::cout << "Index true: " << index << std::endl;
    
    // Calculate speedups
    double speedup_opt_vs_unopt = avg_time_unoptimized / avg_time_optimized;
    double speedup_vec_vs_unopt = avg_time_unoptimized / avg_time_vectorized;
    double speedup_vec_vs_opt = avg_time_optimized / avg_time_vectorized;
    
    std::cout << "\nFinal Performance Summary:" << std::endl;
    std::cout << "Unoptimized average: " << avg_time_unoptimized << "ms" << std::endl;
    std::cout << "Optimized average: " << avg_time_optimized << "ms" << std::endl;
    std::cout << "Vectorized average: " << avg_time_vectorized << "ms" << std::endl;
    std::cout << "Optimized vs Unoptimized speedup: " << speedup_opt_vs_unopt << "x" << std::endl;
    std::cout << "Vectorized vs Unoptimized speedup: " << speedup_vec_vs_unopt << "x" << std::endl;
    std::cout << "Vectorized vs Optimized speedup: " << speedup_vec_vs_opt << "x" << std::endl;
    
    cudaFree(d_arr);
    cudaFree(d_arr_vectorized);
    cudaFree(dev_found_index);
    delete[] h_arr;
    return 0;
}