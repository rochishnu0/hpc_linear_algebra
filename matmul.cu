

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <cmath>
#include <cstdio>
#define CEIL_DIV(a,b) (((a)+(b)-1)/(b))

// Column-major matrix indexing helper
#define CM_IDX(row, col, ld) ((col) * (ld) + (row))

// Function to convert row-major to column-major format
void convert_to_column_major(const std::vector<float>& row_major, std::vector<float>& col_major, 
                           int rows, int cols) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            col_major[CM_IDX(i, j, rows)] = row_major[i * cols + j];
        }
    }
}

// Function to convert column-major to row-major format
void convert_to_row_major(const std::vector<float>& col_major, std::vector<float>& row_major, 
                         int rows, int cols) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            row_major[i * cols + j] = col_major[CM_IDX(i, j, rows)];
        }
    }
}

__global__ void sgemm_naive_col_major(int M, int N, int K, float alpha, const float *A,
                            const float *B, float beta, float *C)
                            {
                                const uint x = blockIdx.x * blockDim.x + (threadIdx.x);
                                const uint y = blockIdx.y * blockDim.y + (threadIdx.y);

                                if (x < M && y < N) {
                                    float sum = 0.0f;
                                    for (int k = 0; k < K; ++k) {
                                        // A is MxK in column-major, B is KxN in column-major
                                        sum += A[CM_IDX(x, k, M)] * B[CM_IDX(k, y, K)];
                                    }
                                    C[CM_IDX(x, y, M)] = alpha * sum + beta * C[CM_IDX(x, y, M)];
                                }
                            }

template<int BLOCK_SIZE>
__global__ void sgemm_shared_mem_block_col_major(int M, int N, int K, float alpha, const float *A,
                            const float *B, float beta, float *C)
                            {
                                const uint cRow = blockIdx.x;
                                const uint cCol = blockIdx.y;

                                // allocate buffer for current block in fast shared mem 
                                __shared__ float As[BLOCK_SIZE*BLOCK_SIZE];
                                __shared__ float Bs[BLOCK_SIZE*BLOCK_SIZE];

                                const uint threadCol = threadIdx.x % BLOCK_SIZE;
                                const uint threadRow = threadIdx.x / BLOCK_SIZE;

                                // Advance pointers to the starting positions (column-major)
                                A += cRow * BLOCK_SIZE + cCol * BLOCK_SIZE * M;
                                B += cRow * BLOCK_SIZE + cCol * BLOCK_SIZE * K;
                                C += cRow * BLOCK_SIZE + cCol * BLOCK_SIZE * M;

                                float tmp = 0.0f;
                                for ( int blkIdx = 0; blkIdx < K; blkIdx += BLOCK_SIZE) {
                                    // Load data in column-major format
                                    As[threadRow * BLOCK_SIZE + threadCol] = A[CM_IDX(threadRow, blkIdx + threadCol, M)];
                                    Bs[threadRow * BLOCK_SIZE + threadCol] = B[CM_IDX(blkIdx + threadRow, threadCol, K)];

                                    // block threads in this block till cache is fully populated 
                                    __syncthreads();

                                    // advance pointers to next block 
                                    A += BLOCK_SIZE;
                                    B += BLOCK_SIZE * K;
                                    
                                    // execute dot product on the currently cached block 
                                    for (int dotIdx=0; dotIdx < BLOCK_SIZE; dotIdx++) {
                                        tmp += As[threadRow * BLOCK_SIZE + dotIdx] * Bs[dotIdx * BLOCK_SIZE + threadCol];
                                    }
                                    __syncthreads();  
                                }  
                                // store result in C (column-major)
                                C[CM_IDX(threadRow, cCol * BLOCK_SIZE + threadCol, M)] = alpha * tmp + beta * C[CM_IDX(threadRow, cCol * BLOCK_SIZE + threadCol, M)];
                            }                        

void run_sgemm_coalesce_col_major(int M, int N, int K, float alpha, const float *A,
                            const float *B, float beta, float *C) 
                            {
                                dim3 gridDim(CEIL_DIV(M,32), CEIL_DIV(N,32));
                                dim3 blockDim(32*32);
                                sgemm_shared_mem_block_col_major<32><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
                            }

template <const int BM, const int BN, const int BK, const int TM>
__global__ void sgemm1DBlocktiling_col_major(int M, int N, int K, float alpha,
                                   const float *A, const float *B, float beta,
                                   float *C) {
  // Column-major version of the 1D block tiling kernel
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  const int threadCol = threadIdx.x % BN;
  const int threadRow = threadIdx.x / BN;

  // allocate space for the current blocktile in SMEM
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // Move blocktile to beginning of A's row and B's column (column-major)
  A += cRow * BM + cCol * BM * M;
  B += cRow * BK + cCol * BN * K;
  C += cRow * BM + cCol * BN * M;

  assert(BM * BK == blockDim.x);
  assert(BN * BK == blockDim.x);
  const uint innerColA = threadIdx.x % BK;
  const uint innerRowA = threadIdx.x / BK;
  const uint innerColB = threadIdx.x % BN;
  const uint innerRowB = threadIdx.x / BN;

  float threadResults[TM] = {0.0};

  // outer loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches (column-major)
    As[innerRowA * BK + innerColA] = A[CM_IDX(innerRowA, bkIdx + innerColA, M)];
    Bs[innerRowB * BN + innerColB] = B[CM_IDX(bkIdx + innerRowB, innerColB, K)];
    __syncthreads();

    // advance blocktile
    A += BK;
    B += BK * K;

    // calculate per-thread results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      float tmpB = Bs[dotIdx * BN + threadCol];
      for (uint resIdx = 0; resIdx < TM; ++resIdx) {
        threadResults[resIdx] +=
            As[(threadRow * TM + resIdx) * BK + dotIdx] * tmpB;
      }
    }
    __syncthreads();
  }

  // write out the results (column-major)
  for (uint resIdx = 0; resIdx < TM; ++resIdx) {
    C[CM_IDX(threadRow * TM + resIdx, cCol * BN + threadCol, M)] =
        alpha * threadResults[resIdx] +
        beta * C[CM_IDX(threadRow * TM + resIdx, cCol * BN + threadCol, M)];
  }
}

void runSgemm1DBlocktiling_col_major(int M, int N, int K, float alpha, float *A, float *B,
    float beta, float *C) {
    const uint BM = 64;
    const uint BN = 64;
    const uint BK = 8;
    const uint TM = 8;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / TM);
    sgemm1DBlocktiling_col_major<BM, BN, BK, TM>
    <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
#define CHECK_CUDA(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " << cudaGetErrorString(error) << std::endl; \
            exit(1); \
        } \
    } while(0)

#define CHECK_CUBLAS(call) \
    do { \
        cublasStatus_t status = call; \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            std::cerr << "cuBLAS error at " << __FILE__ << ":" << __LINE__ << " - " << status << std::endl; \
            exit(1); \
        } \
    } while(0)



// Function to initialize matrix with random values
void initialize_matrix(std::vector<float>& matrix, int size) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    
    for (int i = 0; i < size; ++i) {
        matrix[i] = dis(gen);
    }
}

// Function to check if two matrices are approximately equal
bool matrices_equal(const std::vector<float>& A, const std::vector<float>& B, 
                   int size, float tolerance = 1e-3f) {
    for (int i = 0; i < size; ++i) {
        if (std::abs(A[i] - B[i]) > tolerance) {
            std::cout << "Mismatch at index " << i << ": " << A[i] << " vs " << B[i] 
                      << " (diff: " << std::abs(A[i] - B[i]) << ")" << std::endl;
            return false;
        }
    }
    return true;
}

// Test function for sgemm_shared_mem_block kernel
void test_sgemm_naive() {
    std::cout << "Testing sgemm_shared_mem_block kernel..." << std::endl;
    
    // Test parameters
    const int M = 4096*4;  // Number of rows in A and C
    const int N = 4096*4;  // Number of columns in B and C
    const int K = 4096*4;  // Number of columns in A and rows in B
    const float alpha = 1.0f;
    const float beta = 0.0f;
    
    std::cout << "Matrix dimensions: M=" << M << ", N=" << N << ", K=" << K << std::endl;
    std::cout << "alpha=" << alpha << ", beta=" << beta << std::endl;
    
    // Allocate host memory
    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);
    std::vector<float> h_C(M * N, 0.0f);
    std::vector<float> h_C_cublas(M * N, 0.0f);  // cuBLAS result
    
    // Initialize matrices
    initialize_matrix(h_A, M * K);
    initialize_matrix(h_B, K * N);
    
    std::cout << "Matrices initialized." << std::endl;
    std::cout << "Sample A values: " << h_A[0] << ", " << h_A[1] << ", " << h_A[2] << std::endl;
    std::cout << "Sample B values: " << h_B[0] << ", " << h_B[1] << ", " << h_B[2] << std::endl;
    
    // Allocate device memory
    float *d_A, *d_B, *d_C, *d_C_cublas;
    CHECK_CUDA(cudaMalloc(&d_A, M * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_B, K * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_C, M * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_C_cublas, M * N * sizeof(float)));
    
    // Copy data to device
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_C, h_C.data(), M * N * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_C_cublas, h_C_cublas.data(), M * N * sizeof(float), cudaMemcpyHostToDevice));
    
    std::cout << "Data copied to device." << std::endl;
    
    // Configure kernel launch parameters
    dim3 blockDim(32,32);
    dim3 gridDim((N + blockDim.x - 1) / blockDim.x, (M + blockDim.y - 1) / blockDim.y);
    
    std::cout << "Grid dimensions: (" << gridDim.x << ", " << gridDim.y << ")" << std::endl;
    std::cout << "Block dimensions: (" << blockDim.x << ", " << blockDim.y << ")" << std::endl;
    
    // Warm up GPU
    runSgemm1DBlocktiling_col_major(M, N, K, alpha, d_A, d_B, beta, d_C);
    CHECK_CUDA(cudaGetLastError());  // Check for kernel launch errors
    CHECK_CUDA(cudaDeviceSynchronize());
    
    // Time the kernel
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    
    const int num_runs = 10;
    CHECK_CUDA(cudaEventRecord(start));
    
    for (int i = 0; i < num_runs; ++i) {
        runSgemm1DBlocktiling_col_major(M, N, K, alpha, d_A, d_B, beta, d_C);
        CHECK_CUDA(cudaGetLastError());  // Check for kernel launch errors
    }
    
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    
    float elapsed_time;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_time, start, stop));
    elapsed_time /= num_runs;  // Average time
    
    std::cout << "Average kernel execution time: " << elapsed_time << " ms" << std::endl;
    
    // Calculate performance metrics
    double gflops = (2.0 * M * N * K) / (elapsed_time * 1e-3) / 1e9;
    std::cout << "Performance: " << gflops << " GFLOPS" << std::endl;
    
    // Copy result back to host
    CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    
    std::cout << "Result copied back to host." << std::endl;
    std::cout << "Sample kernel result: " << h_C[0] << ", " << h_C[1] << ", " << h_C[2] << std::endl;
    
    // Compare with cuBLAS
    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));
    
    auto cublas_start = std::chrono::high_resolution_clock::now();
    CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                            N, M, K,
                            &alpha,
                            d_B, N,
                            d_A, K,
                            &beta,
                            d_C_cublas, N));
    CHECK_CUDA(cudaDeviceSynchronize());
    auto cublas_end = std::chrono::high_resolution_clock::now();
    
    auto cublas_duration = std::chrono::duration_cast<std::chrono::milliseconds>(cublas_end - cublas_start);
    std::cout << "cuBLAS time: " << cublas_duration.count() << " ms" << std::endl;
    
    CHECK_CUDA(cudaMemcpy(h_C_cublas.data(), d_C_cublas, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    
    // Verify correctness
    bool cublas_match = matrices_equal(h_C, h_C_cublas, M * N);
    
    std::cout << "\n=== RESULTS ===" << std::endl;
    std::cout << "Correctness vs cuBLAS: " << (cublas_match ? "PASSED" : "FAILED") << std::endl;
    
    double cublas_gflops = (2.0 * M * N * K) / (cublas_duration.count() * 1e-3) / 1e9;
    std::cout << "cuBLAS performance: " << cublas_gflops << " GFLOPS" << std::endl;
    std::cout << "Efficiency vs cuBLAS: " << (gflops / cublas_gflops) * 100.0 << "%" << std::endl;
    
    // Cleanup
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUDA(cudaFree(d_C_cublas));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUBLAS(cublasDestroy(handle));
    
    std::cout << "Memory cleaned up." << std::endl;
}

int main() {
    // Print GPU information
    int deviceCount;
    CHECK_CUDA(cudaGetDeviceCount(&deviceCount));
    
    if (deviceCount == 0) {
        std::cerr << "No CUDA-capable devices found!" << std::endl;
        return 1;
    }
    
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    
    std::cout << "=== DEVICE INFO ===" << std::endl;
    std::cout << "Device: " << prop.name << std::endl;
    std::cout << "Compute Capability: " << prop.major << "." << prop.minor << std::endl;
    std::cout << "Global Memory: " << prop.totalGlobalMem / (1024*1024) << " MB" << std::endl;
    std::cout << "Shared Memory per Block: " << prop.sharedMemPerBlock / 1024 << " KB" << std::endl;
    std::cout << "Max Threads per Block: " << prop.maxThreadsPerBlock << std::endl;
    std::cout << "Warp Size: " << prop.warpSize << std::endl;
    std::cout << "===================" << std::endl << std::endl;
    
    // Run the test
    test_sgemm_naive();
    
    return 0;
}