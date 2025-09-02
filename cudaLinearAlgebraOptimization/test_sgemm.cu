#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cassert>
#include "my_sgemm_kernel.cu"

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s %d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

#define CHECK_CUBLAS(call) \
    do { \
        cublasStatus_t status = (call); \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            fprintf(stderr, "cuBLAS error at %s %d\n", __FILE__, __LINE__); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

void fill_matrix(float* mat, int rows, int cols) {
    // Fill matrix in column-major order to match cuBLAS
    for (int j = 0; j < cols; ++j) {
        for (int i = 0; i < rows; ++i) {
            mat[i + j * rows] = static_cast<float>(rand()) / RAND_MAX;
        }
    }
}

bool compare_matrices(const float* a, const float* b, int n, float tol=1e-2) {
    float max_diff = 0.0f;
    int max_diff_idx = -1;
    for (int i = 0; i < n; ++i) {
        float diff = fabs(a[i] - b[i]);
        if (diff > max_diff) {
            max_diff = diff;
            max_diff_idx = i;
        }
        if (diff > tol) {
            printf("Mismatch at index %d: custom=%.6f, cublas=%.6f, diff=%.6f\n", 
                   i, a[i], b[i], diff);
            return false;
        }
    }
    printf("Max difference: %.6f at index %d\n", max_diff, max_diff_idx);
    return true;
}



int main() {
    // Matrix sizes to test
    const int sizes[] = {512, 1024, 2048, 4096, 8192, 16384};
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;

    // Kernel template parameters (tune as needed)
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 16;
    constexpr int WM = 64;
    constexpr int WN = 32;
    constexpr int WNITER = 2;
    constexpr int TM = 4;
    constexpr int TN = 4;
    constexpr int NUM_THREADS = 256;

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    for (int s = 0; s < sizeof(sizes)/sizeof(sizes[0]); ++s) {
        int M = sizes[s];
        int N = sizes[s];
        int K = sizes[s];
        printf("\nTesting size: %d x %d x %d\n", M, N, K);
        
        // Check if dimensions are compatible with kernel parameters
        if (M % BM != 0 || N % BN != 0 || K % BK != 0) {
            printf("Warning: Matrix dimensions not perfectly divisible by block sizes\n");
            printf("M=%d %% BM=%d = %d\n", M, BM, M % BM);
            printf("N=%d %% BN=%d = %d\n", N, BN, N % BN);
            printf("K=%d %% BK=%d = %d\n", K, BK, K % BK);
        }

        size_t bytes_A = M * K * sizeof(float);
        size_t bytes_B = K * N * sizeof(float);
        size_t bytes_C = M * N * sizeof(float);

        float *h_A = (float*)malloc(bytes_A);
        float *h_B = (float*)malloc(bytes_B);
        float *h_C = (float*)malloc(bytes_C);
        float *h_C_cublas = (float*)malloc(bytes_C);

        fill_matrix(h_A, M, K);
        fill_matrix(h_B, K, N);
        for (int i = 0; i < M * N; ++i) h_C[i] = 0.0f;
        for (int i = 0; i < M * N; ++i) h_C_cublas[i] = 0.0f;

        float *d_A, *d_B, *d_C, *d_C_cublas;
        CHECK_CUDA(cudaMalloc(&d_A, bytes_A));
        CHECK_CUDA(cudaMalloc(&d_B, bytes_B));
        CHECK_CUDA(cudaMalloc(&d_C, bytes_C));
        CHECK_CUDA(cudaMalloc(&d_C_cublas, bytes_C));

        CHECK_CUDA(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_C, h_C, bytes_C, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_C_cublas, h_C_cublas, bytes_C, cudaMemcpyHostToDevice));



        // Launch custom kernel
        dim3 block(NUM_THREADS);
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

        CHECK_CUDA(cudaEventRecord(start));
        runSgemmDoubleBuffering2<BM, BN, BK, WM, WN, WNITER, TM, TN, NUM_THREADS><<<grid, block>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms_custom = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_custom, start, stop));

        // cuBLAS SGEMM (using the correct approach from the working example)
        const float alf = alpha;
        const float bet = beta;
        const float *A = d_A;
        const float *B = d_B;
        float *C = d_C_cublas;

        CHECK_CUDA(cudaEventRecord(start));
        // Use standard cuBLAS call: C = alpha * A * B + beta * C
        // A: MxK matrix, B: KxN matrix, C: MxN matrix
        CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alf, A, M, B, K, &bet, C, M));
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms_cublas = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_cublas, start, stop));

        // Copy results back
        CHECK_CUDA(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_C_cublas, d_C_cublas, bytes_C, cudaMemcpyDeviceToHost));

        // Calculate GFLOPS
        float gflops_custom = (2.0f * M * N * K) / (ms_custom * 1e6);
        float gflops_cublas = (2.0f * M * N * K) / (ms_cublas * 1e6);
        
        // Performance results
        printf("Custom kernel time: %.3f ms, GFLOPS: %.2f\n", ms_custom, gflops_custom);
        printf("cuBLAS time: %.3f ms, GFLOPS: %.2f\n", ms_cublas, gflops_cublas);
        printf("Speedup (cuBLAS/Custom): %.2fx\n", ms_cublas / ms_custom);

        // Cleanup for this size
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        cudaFree(d_C_cublas);
        free(h_A);
        free(h_B);
        free(h_C);
        free(h_C_cublas);

    }

    cublasDestroy(handle);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
} 