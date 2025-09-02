#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

template<int BLOCK_SIZE>
__global__ void matMul(float* C, float* A, float* B, int M, int K, int N){
    __shared__ float sharedA[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float sharedB[BLOCK_SIZE][BLOCK_SIZE];
    
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    // Calculate the row and column of the C element to work on
    int row = by * BLOCK_SIZE + ty;
    int col = bx * BLOCK_SIZE + tx;
    
    float cSub = 0;
    
    // Loop over all the sub-matrices of A and B required to compute the C sub-matrix
    for (int m = 0; m < (K + BLOCK_SIZE - 1) / BLOCK_SIZE; ++m) {
        // Collaborative loading of A and B sub-matrices into shared memory
        if (row < M && m * BLOCK_SIZE + tx < K) {
            sharedA[ty][tx] = A[row * K + m * BLOCK_SIZE + tx];
        } else {
            sharedA[ty][tx] = 0.0f;
        }
        
        if (m * BLOCK_SIZE + ty < K && col < N) {
            sharedB[ty][tx] = B[(m * BLOCK_SIZE + ty) * N + col];
        } else {
            sharedB[ty][tx] = 0.0f;
        }
        
        __syncthreads();
        
        // Compute the dot product for this sub-matrix
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            cSub += sharedA[ty][k] * sharedB[k][tx];
        }
        
        __syncthreads();
    }
    
    // Write the C sub-matrix back to global memory
    if (row < M && col < N) {
        C[row * N + col] = cSub;
    }
}

// CPU reference implementation
void matMulCPU(float* C, float* A, float* B, int M, int K, int N) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// Function to initialize matrices with random values
void initMatrices(float* A, float* B, int M, int K, int N) {
    for (int i = 0; i < M * K; i++) {
        A[i] = (float)rand() / RAND_MAX;
    }
    for (int i = 0; i < K * N; i++) {
        B[i] = (float)rand() / RAND_MAX;
    }
}

// Function to compare results
bool compareResults(float* C1, float* C2, int size, float tolerance = 1e-3) {
    for (int i = 0; i < size; i++) {
        if (fabs(C1[i] - C2[i]) > tolerance) {
            printf("Mismatch at index %d: CPU=%f, GPU=%f\n", i, C1[i], C2[i]);
            return false;
        }
    }
    return true;
}

// Test function
void testMatMul() {
    const int BLOCK_SIZE = 16;
    const int M = 512;  // Matrix A is M x K
    const int K = 256;  // Matrix A is M x K, Matrix B is K x N
    const int N = 512;  // Matrix B is K x N
    
    size_t sizeA = M * K * sizeof(float);
    size_t sizeB = K * N * sizeof(float);
    size_t sizeC = M * N * sizeof(float);
    
    // Allocate host memory
    float *h_A = (float*)malloc(sizeA);
    float *h_B = (float*)malloc(sizeB);
    float *h_C = (float*)malloc(sizeC);
    float *h_C_ref = (float*)malloc(sizeC);
    
    // Initialize matrices
    initMatrices(h_A, h_B, M, K, N);
    
    // Allocate device memory
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, sizeA);
    cudaMalloc(&d_B, sizeB);
    cudaMalloc(&d_C, sizeC);
    
    // Copy data to device
    cudaMemcpy(d_A, h_A, sizeA, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, sizeB, cudaMemcpyHostToDevice);
    
    // Launch kernel
    dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridDim((N + BLOCK_SIZE - 1) / BLOCK_SIZE, (M + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    matMul<BLOCK_SIZE><<<gridDim, blockDim>>>(d_C, d_A, d_B, M, K, N);
    
    // Copy result back to host
    cudaMemcpy(h_C, d_C, sizeC, cudaMemcpyDeviceToHost);
    
    // Compute reference result on CPU
    matMulCPU(h_C_ref, h_A, h_B, M, K, N);
    
    // Compare results
    bool match = compareResults(h_C_ref, h_C, M * N);
    printf("Matrix multiplication test: %s\n", match ? "PASSED" : "FAILED");
    
    // Cleanup
    free(h_A);
    free(h_B);
    free(h_C);
    free(h_C_ref);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

// Comprehensive test function with multiple sizes and timing
void comprehensiveTest() {
    printf("=== Comprehensive Matrix Multiplication Test ===\n");
    
    // Test different matrix sizes
    int testCases[][3] = {
        {128, 64, 128},   // Small matrices
        {256, 128, 256},  // Medium matrices
        {512, 256, 512},  // Large matrices
        {1024, 512, 1024} // Very large matrices
    };
    
    const int BLOCK_SIZE = 16;
    const int numTests = sizeof(testCases) / sizeof(testCases[0]);
    
    for (int t = 0; t < numTests; t++) {
        int M = testCases[t][0];
        int K = testCases[t][1];
        int N = testCases[t][2];
        
        printf("\nTest %d: A(%dx%d) * B(%dx%d) = C(%dx%d)\n", 
               t+1, M, K, K, N, M, N);
        
        size_t sizeA = M * K * sizeof(float);
        size_t sizeB = K * N * sizeof(float);
        size_t sizeC = M * N * sizeof(float);
        
        // Allocate host memory
        float *h_A = (float*)malloc(sizeA);
        float *h_B = (float*)malloc(sizeB);
        float *h_C = (float*)malloc(sizeC);
        float *h_C_ref = (float*)malloc(sizeC);
        
        // Initialize matrices
        initMatrices(h_A, h_B, M, K, N);
        
        // Allocate device memory
        float *d_A, *d_B, *d_C;
        cudaMalloc(&d_A, sizeA);
        cudaMalloc(&d_B, sizeB);
        cudaMalloc(&d_C, sizeC);
        
        // Copy data to device
        cudaMemcpy(d_A, h_A, sizeA, cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, h_B, sizeB, cudaMemcpyHostToDevice);
        
        // Launch kernel with timing
        dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
        dim3 gridDim((N + BLOCK_SIZE - 1) / BLOCK_SIZE, (M + BLOCK_SIZE - 1) / BLOCK_SIZE);
        
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        cudaEventRecord(start);
        matMul<BLOCK_SIZE><<<gridDim, blockDim>>>(d_C, d_A, d_B, M, K, N);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        float gpuTime;
        cudaEventElapsedTime(&gpuTime, start, stop);
        
        // Copy result back to host
        cudaMemcpy(h_C, d_C, sizeC, cudaMemcpyDeviceToHost);
        
        // Compute reference result on CPU with timing
        clock_t cpuStart = clock();
        matMulCPU(h_C_ref, h_A, h_B, M, K, N);
        clock_t cpuEnd = clock();
        float cpuTime = ((float)(cpuEnd - cpuStart)) / CLOCKS_PER_SEC * 1000.0f; // Convert to ms
        
        // Compare results
        bool match = compareResults(h_C_ref, h_C, M * N);
        printf("  Result: %s\n", match ? "PASSED" : "FAILED");
        printf("  GPU Time: %.3f ms\n", gpuTime);
        printf("  CPU Time: %.3f ms\n", cpuTime);
        printf("  Speedup: %.2fx\n", cpuTime / gpuTime);
        
        // Cleanup
        free(h_A);
        free(h_B);
        free(h_C);
        free(h_C_ref);
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
}

int main() {
    // Simple test
    testMatMul();
    
    // Comprehensive test
    comprehensiveTest();
    
    return 0;
}