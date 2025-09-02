#include <iostream>
#include <algorithm>
#include <cuda_runtime.h>
#include <chrono>
#include <random>
#include <cuda_profiler_api.h>

using namespace std;

// Optimized swap function with better memory access
__device__ void swap(int *a, int *b) {
    int temp = *a;
    *a = *b;
    *b = temp;
}

// Optimized kernel with better thread utilization and memory access
__global__ void bitonicSortKernelOptimized(int *a, int n, int start, int len, int distance, bool ascending) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    
    // Ensure we're within the valid range for this segment
    if (i >= start && i < start + len - distance) {
        int left = i;
        int right = i + distance;
        
        // Load values to registers for better performance
        int leftVal = a[left];
        int rightVal = a[right];
        
        bool shouldSwap = (ascending && leftVal > rightVal) || (!ascending && leftVal < rightVal);
        
        if (shouldSwap) {
            a[left] = rightVal;
            a[right] = leftVal;
        }
    }
}

// Alternative kernel using shared memory for better performance
__global__ void bitonicSortKernelShared(int *a, int n, int start, int len, int distance, bool ascending) {
    extern __shared__ int sharedMem[];
    
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    int localIdx = threadIdx.x;
    
    // Load data into shared memory if within range
    if (i >= start && i < start + len) {
        sharedMem[localIdx] = a[i];
    } else {
        sharedMem[localIdx] = INT_MAX; // Sentinel value
    }
    
    __syncthreads();
    
    // Perform bitonic sort within shared memory
    if (i >= start && i < start + len - distance) {
        int left = localIdx;
        int right = localIdx + distance;
        
        if (right < blockDim.x && sharedMem[left] != INT_MAX && sharedMem[right] != INT_MAX) {
            bool shouldSwap = (ascending && sharedMem[left] > sharedMem[right]) || 
                             (!ascending && sharedMem[left] < sharedMem[right]);
            
            if (shouldSwap) {
                int temp = sharedMem[left];
                sharedMem[left] = sharedMem[right];
                sharedMem[right] = temp;
            }
        }
    }
    
    __syncthreads();
    
    // Write back to global memory
    if (i >= start && i < start + len) {
        a[i] = sharedMem[localIdx];
    }
}

void bitonicSortOptimized(int a[], int n) {
    int *d_a;
    cudaMalloc(&d_a, n * sizeof(int));
    cudaMemcpy(d_a, a, n * sizeof(int), cudaMemcpyHostToDevice);
    
    // Optimize thread block size for better occupancy
    int nThreads = 256; // Good for most modern GPUs
    int nBlocks = (n + nThreads - 1) / nThreads;
    
    // Use CUDA streams for better performance
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    
    for (int len = 2; len <= n; len *= 2) {
        for (int start = 0; start < n; start += len) {
            bool ascending = (start / len) % 2 == 0;
            
            for (int distance = len / 2; distance > 0; distance /= 2) {
                // Use optimized kernel with stream
                bitonicSortKernelOptimized<<<nBlocks, nThreads, 0, stream>>>(
                    d_a, n, start, len, distance, ascending);
            }
        }
    }
    
    // Only synchronize once at the end
    cudaStreamSynchronize(stream);
    cudaMemcpy(a, d_a, n * sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaStreamDestroy(stream);
    cudaFree(d_a);
}

// Alternative implementation using shared memory
void bitonicSortShared(int a[], int n) {
    int *d_a;
    cudaMalloc(&d_a, n * sizeof(int));
    cudaMemcpy(d_a, a, n * sizeof(int), cudaMemcpyHostToDevice);
    
    int nThreads = 256;
    int nBlocks = (n + nThreads - 1) / nThreads;
    int sharedMemSize = nThreads * sizeof(int);
    
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    
    for (int len = 2; len <= n; len *= 2) {
        for (int start = 0; start < n; start += len) {
            bool ascending = (start / len) % 2 == 0;
            
            for (int distance = len / 2; distance > 0; distance /= 2) {
                bitonicSortKernelShared<<<nBlocks, nThreads, sharedMemSize, stream>>>(
                    d_a, n, start, len, distance, ascending);
            }
        }
    }
    
    cudaStreamSynchronize(stream);
    cudaMemcpy(a, d_a, n * sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaStreamDestroy(stream);
    cudaFree(d_a);
}

int main() {
    const int n = 1024;
    int *a = new int[n];
    int *b = new int[n]; // For comparison
    
    // Initialize with random values
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(1, 1000);
    
    for (int i = 0; i < n; i++) {
        a[i] = dis(gen);
        b[i] = a[i]; // Copy for comparison
    }
    
    cout << "Testing optimized bitonic sort..." << endl;
    
    // Test optimized version
    auto start = std::chrono::high_resolution_clock::now();
    bitonicSortOptimized(a, n);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration_opt = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    // Test shared memory version
    start = std::chrono::high_resolution_clock::now();
    bitonicSortShared(b, n);
    end = std::chrono::high_resolution_clock::now();
    auto duration_shared = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    // Verify sorting
    bool isSorted_opt = true, isSorted_shared = true;
    for (int i = 1; i < n; i++) {
        if (a[i] < a[i-1]) isSorted_opt = false;
        if (b[i] < b[i-1]) isSorted_shared = false;
    }
    
    cout << "Array size: " << n << endl;
    cout << "Optimized version time: " << duration_opt.count() << " microseconds" << endl;
    cout << "Shared memory version time: " << duration_shared.count() << " microseconds" << endl;
    cout << "Optimized correctly sorted: " << (isSorted_opt ? "Yes" : "No") << endl;
    cout << "Shared memory correctly sorted: " << (isSorted_shared ? "Yes" : "No") << endl;
    
    delete[] a;
    delete[] b;
    return 0;
} 