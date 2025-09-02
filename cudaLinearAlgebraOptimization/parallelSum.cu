// parallel sum of a one dimensional array
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>

// CUDA kernel for parallel reduction to calculate sum
__global__ void reduceSum(int *input, int *output, int n) {
    extern __shared__ int sdata[];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data into shared memory
    if (gid < n) {
        sdata[tid] = input[gid];
    } else {
        sdata[tid] = 0;
    }
    __syncthreads();
    
    // Perform reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }
    
    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}

// Host function to calculate sum using CPU for verification
int cpuSum(int *data, int n) {
    int sum = 0;
    for (int i = 0; i < n; i++) {
        sum += data[i];
    }
    return sum;
}

// Function to get current time in microseconds
double get_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000000.0 + tv.tv_usec;
}

int main() {
    const int N = 100000000; // Size of the array (100 million elements)
    int *h_data, *h_result;
    int *d_data, *d_result;
    
    // Allocate host memory
    h_data = (int*)malloc(N * sizeof(int));
    h_result = (int*)malloc(sizeof(int));
    
    // Initialize data with random values
    srand(time(NULL));
    for (int i = 0; i < N; i++) {
        h_data[i] = rand() % 100; // Random values between 0-99
    }
    
    // Time CPU calculation
    double cpu_start = get_time();
    int cpu_sum = cpuSum(h_data, N);
    double cpu_end = get_time();
    double cpu_time = (cpu_end - cpu_start) / 1000.0; // Convert to milliseconds
    
    printf("CPU Sum: %d\n", cpu_sum);
    printf("CPU Time: %.3f ms\n", cpu_time);
    
    // Allocate device memory
    cudaError_t err;
    err = cudaMalloc(&d_data, N * sizeof(int));
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
        return -1;
    }
    
    err = cudaMalloc(&d_result, sizeof(int));
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
        return -1;
    }
    
    // Copy data from host to device
    err = cudaMemcpy(d_data, h_data, N * sizeof(int), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
        return -1;
    }
    
    // Define grid and block dimensions
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    
    printf("Grid size: %d, Block size: %d\n", gridSize, blockSize);
    
    // Allocate memory for intermediate results
    int *d_intermediate;
    err = cudaMalloc(&d_intermediate, gridSize * sizeof(int));
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
        return -1;
    }
    
    // Time GPU calculation
    double gpu_start = get_time();
    
    // First reduction pass
    int numInput = N;
    int *d_in = d_data;
    int *d_out = d_intermediate;
    int numBlocks = gridSize;
    
    while (numBlocks > 1) {
        reduceSum<<<numBlocks, blockSize, blockSize * sizeof(int)>>>(d_in, d_out, numInput);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("Kernel launch error: %s\n", cudaGetErrorString(err));
            return -1;
        }
        numInput = numBlocks;
        numBlocks = (numInput + blockSize - 1) / blockSize;
        // Swap input and output for next pass
        int *tmp = d_in;
        d_in = d_out;
        d_out = tmp;
    }
    // Final reduction (numBlocks == 1)
    reduceSum<<<1, blockSize, blockSize * sizeof(int)>>>(d_in, d_result, numInput);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("Final kernel launch error: %s\n", cudaGetErrorString(err));
        return -1;
    }
    
    // Copy result back to host
    err = cudaMemcpy(h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
        return -1;
    }
    
    double gpu_end = get_time();
    double gpu_time = (gpu_end - gpu_start) / 1000.0; // Convert to milliseconds
    
    printf("GPU Sum: %d\n", *h_result);
    printf("GPU Time: %.3f ms\n", gpu_time);
    printf("Verification: %s\n", (cpu_sum == *h_result) ? "PASSED" : "FAILED");
    
    // Performance comparison
    if (cpu_time > 0) {
        double speedup = cpu_time / gpu_time;
        printf("Speedup: %.2fx\n", speedup);
    }
    
    // Clean up
    free(h_data);
    free(h_result);
    cudaFree(d_data);
    cudaFree(d_result);
    cudaFree(d_intermediate);
    
    return 0;
}
