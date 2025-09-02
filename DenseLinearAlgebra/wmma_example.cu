#include <cuda_runtime.h>
#include <stdio.h>
#include <iostream>
#include <mma.h>
#include <cooperative_groups.h>

using namespace nvcuda::wmma;
namespace cg = cooperative_groups;


// The only dimensions currently supported by WMMA
const int WMMA_M = 16;
const int WMMA_N = 16;
const int WMMA_K = 16;
 
__global__ void wmma_example(half *a, half *b, float *c, 
                             int M, int N, int K, 
                             float alpha, float beta) 
{
 
    // Leading dimensions. Packed with no transpositions.
    int lda = M;
    int ldb = K;
    int ldc = M;
     
    // Tile using a 2D grid
    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    int warpN = (blockIdx.y * blockDim.y + threadIdx.y);

    // Declare the fragments
    fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, half, col_major> a_frag;
    fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, half, col_major> b_frag;
    fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;
    fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    fill_fragment(acc_frag, 0.0f);

    // Loop over the K-dimension
    for (int i = 0; i < K; i += WMMA_K) {
        int aRow = warpM * WMMA_M;
        int aCol = i;
        int bRow = i;
        int bCol = warpN * WMMA_N;
        
        // Bounds checking
        if (aRow < M && aCol < K && bRow < K && bCol < N) {
            // Load the inputs
            load_matrix_sync(a_frag, a + aRow + aCol * lda, lda);
            load_matrix_sync(b_frag, b + bRow + bCol * ldb, ldb);
    
            // Perform the matrix multiplication
            mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        }
    }

    // Load in current value of c, scale by beta, and add to result scaled by alpha
    int cRow = warpM * WMMA_M;
    int cCol = warpN * WMMA_N;
    
    if (cRow < M && cCol < N) {
        load_matrix_sync(c_frag, c + cRow + cCol * ldc, ldc, mem_col_major);
        
        for(int i=0; i < c_frag.num_elements; i++) {
            c_frag.x[i] = alpha * acc_frag.x[i] + beta * c_frag.x[i];
        }
               // Store the output
        store_matrix_sync(c + cRow + cCol * ldc, c_frag, ldc, mem_col_major);
    }
}

// Host function to test WMMA
int main() {
    // Test dimensions
    int M = 64;
    int N = 64;
    int K = 64;
    
    // Allocate host memory
    half *h_a = new half[M * K];
    half *h_b = new half[K * N];
    float *h_c = new float[M * N];
    float *h_c_ref = new float[M * N];
    
    // Initialize input matrices
    for (int i = 0; i < M * K; i++) {
        h_a[i] = __float2half(1.0f);
    }
    for (int i = 0; i < K * N; i++) {
        h_b[i] = __float2half(1.0f);
    }
    for (int i = 0; i < M * N; i++) {
        h_c[i] = 0.0f;
        h_c_ref[i] = 0.0f;
    }
    
    // Allocate device memory
    half *d_a, *d_b;
    float *d_c;
    
    cudaMalloc(&d_a, M * K * sizeof(half));
    cudaMalloc(&d_b, K * N * sizeof(half));
    cudaMalloc(&d_c, M * N * sizeof(float));
    
    // Copy data to device
    cudaMemcpy(d_a, h_a, M * K * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, K * N * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, h_c, M * N * sizeof(float), cudaMemcpyHostToDevice);
    
    // Launch kernel
    dim3 blockDim(32, 4); // 128 threads per block
    dim3 gridDim((M + WMMA_M - 1) / WMMA_M, (N + WMMA_N - 1) / WMMA_N);
    
    float alpha = 1.0f;
    float beta = 0.0f;
    
    std::cout << "Launching WMMA kernel..." << std::endl;
    wmma_example<<<gridDim, blockDim>>>(d_a, d_b, d_c, M, N, K, alpha, beta);
    
    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cout << "CUDA error: " << cudaGetErrorString(err) << std::endl;
        return -1;
    }
    
    // Copy result back to host
    cudaMemcpy(h_c, d_c, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    
    // Print first few results
    std::cout << "First 10 results:" << std::endl;
    for (int i = 0; i < 10; i++) {
        std::cout << h_c[i] << " ";
    }
    std::cout << std::endl;
    
    // Cleanup
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
    delete[] h_c_ref;
    
    std::cout << "WMMA example completed successfully!" << std::endl;
    return 0;
}

