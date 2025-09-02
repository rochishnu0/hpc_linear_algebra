#include <cuda_runtime.h>
#include <stdio.h>

__global__ void dotProductKernel(const float *x, const float *y, float *result, int n){
    __shared__ float shared_sum[256]; // Increased size for safety
    int tid = threadIdx.x;
    int global_idx = blockIdx.x * blockDim.x + tid;
    float localSum = 0.0f;

    // Each thread processes 4 elements using coalesced memory access
    int base_idx = global_idx * 4;
    
    if (base_idx + 3 < n) {
        // Use float4 for vectorized access with coalesced memory pattern
        const float4* x_vec = reinterpret_cast<const float4*>(x);
        const float4* y_vec = reinterpret_cast<const float4*>(y);
        float4 vecA = x_vec[global_idx];
        float4 vecB = y_vec[global_idx];
        localSum = vecA.x * vecB.x + vecA.y * vecB.y + vecA.z * vecB.z + vecA.w * vecB.w;
    } else if (base_idx < n) {
        // Handle remaining elements that don't fit in float4
        // Use coalesced access pattern
        for (int i = 0; i < 4 && (base_idx + i) < n; i++) {
            localSum += x[base_idx + i] * y[base_idx + i];
        }
    }
    
    // Store in shared memory with proper indexing to avoid bank conflicts
    shared_sum[tid] = localSum;
    __syncthreads();

    // Reduction in shared memory with bank conflict avoidance
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}

// Alternative kernel for better memory coalescing
__global__ void dotProductKernelCoalesced(const float *x, const float *y, float *result, int n){
    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    int global_idx = blockIdx.x * blockDim.x + tid;
    float localSum = 0.0f;

    // Process elements with better coalescing pattern
    int elements_per_thread = 4;
    int start_idx = global_idx * elements_per_thread;
    
    // Coalesced memory access pattern
    for (int i = 0; i < elements_per_thread; i++) {
        int idx = start_idx + i;
        if (idx < n) {
            localSum += x[idx] * y[idx];
        }
    }
    
    shared_sum[tid] = localSum;
    __syncthreads();

    // Reduction with bank conflict avoidance
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}

extern "C" float dotProduct(const float *x, const float *y, int n){
    if (n <= 0) return 0.0f;
    
    float *d_a, *d_b, *d_result;
    
    // Allocate device memory with proper alignment
    size_t size = n * sizeof(float);
    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_result, sizeof(float));
    
    // Initialize result to zero
    float zero = 0.0f;
    cudaMemcpy(d_result, &zero, sizeof(float), cudaMemcpyHostToDevice);

    // Copy data to device
    cudaMemcpy(d_a, x, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, y, size, cudaMemcpyHostToDevice);

    // Calculate grid and block dimensions
    int threadsPerBlock = 64; // Each thread processes 4 elements
    int total_elements_per_block = threadsPerBlock * 4;
    int blocksPerGrid = (n + total_elements_per_block - 1) / total_elements_per_block;
    
    // Check if we can use vectorized kernel (requires proper alignment)
    bool use_vectorized = (n % 4 == 0) && (n >= 4);
    
    if (use_vectorized) {
        // Launch vectorized kernel
        dotProductKernel<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_result, n);
    } else {
        // Launch coalesced kernel for better memory access
        dotProductKernelCoalesced<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_result, n);
    }
    
    // Check for kernel launch errors
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        printf("Kernel launch error: %s\n", cudaGetErrorString(error));
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_result);
        return 0.0f;
    }

    // Copy result back to host
    float result;
    cudaMemcpy(&result, d_result, sizeof(float), cudaMemcpyDeviceToHost);
    
    // Clean up
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_result);
    
    return result;
}