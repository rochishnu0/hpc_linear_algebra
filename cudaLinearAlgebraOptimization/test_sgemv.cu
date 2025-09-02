#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cassert>
#include "my_sgemv_kernel.cu"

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

void fill_vector(float* vec, int n) {
    for (int i = 0; i < n; ++i) {
        vec[i] = static_cast<float>(rand()) / RAND_MAX;
    }
}

bool compare_vectors(const float* a, const float* b, int n, float tol=1e-2) {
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
    constexpr int BK = 32;
    constexpr int WM = 64;
    constexpr int WMITER = 2;
    constexpr int TM = 4;
    constexpr int NUM_THREADS = 256;

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    for (int s = 0; s < sizeof(sizes)/sizeof(sizes[0]); ++s) {
        int M = sizes[s];
        int N = sizes[s];
        printf("\nTesting size: %d x %d\n", M, N);
        
        // Check if dimensions are compatible with kernel parameters
        if (M % BM != 0 || N % BK != 0) {
            printf("Warning: Matrix dimensions not perfectly divisible by block sizes\n");
            printf("M=%d %% BM=%d = %d\n", M, BM, M % BM);
            printf("N=%d %% BK=%d = %d\n", N, BK, N % BK);
        }

        size_t bytes_A = M * N * sizeof(float);
        size_t bytes_x = N * sizeof(float);
        size_t bytes_y = M * sizeof(float);

        float *h_A = (float*)malloc(bytes_A);
        float *h_x = (float*)malloc(bytes_x);
        float *h_y = (float*)malloc(bytes_y);
        float *h_y_cublas = (float*)malloc(bytes_y);

        fill_matrix(h_A, M, N);
        fill_vector(h_x, N);
        for (int i = 0; i < M; ++i) h_y[i] = 0.0f;
        for (int i = 0; i < M; ++i) h_y_cublas[i] = 0.0f;

        float *d_A, *d_x, *d_y, *d_y_cublas;
        CHECK_CUDA(cudaMalloc(&d_A, bytes_A));
        CHECK_CUDA(cudaMalloc(&d_x, bytes_x));
        CHECK_CUDA(cudaMalloc(&d_y, bytes_y));
        CHECK_CUDA(cudaMalloc(&d_y_cublas, bytes_y));

        CHECK_CUDA(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, h_x, bytes_x, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_y, h_y, bytes_y, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_y_cublas, h_y_cublas, bytes_y, cudaMemcpyHostToDevice));

        // Launch custom kernel
        dim3 block(NUM_THREADS);
        dim3 grid((M + BM - 1) / BM);

        CHECK_CUDA(cudaEventRecord(start));
        runSgemvDoubleBuffering<BM, BK, WM, WMITER, TM, NUM_THREADS><<<grid, block>>>(M, N, alpha, d_A, d_x, beta, d_y);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms_custom = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_custom, start, stop));

        // cuBLAS SGEMV
        const float alf = alpha;
        const float bet = beta;
        const float *A = d_A;
        const float *x = d_x;
        float *y = d_y_cublas;

        CHECK_CUDA(cudaEventRecord(start));
        // Use standard cuBLAS call: y = alpha * A * x + beta * y
        // A: MxN matrix, x: Nx1 vector, y: Mx1 vector
        CHECK_CUBLAS(cublasSgemv(handle, CUBLAS_OP_N, M, N, &alf, A, M, x, 1, &bet, y, 1));
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms_cublas = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_cublas, start, stop));

        // Copy results back
        CHECK_CUDA(cudaMemcpy(h_y, d_y, bytes_y, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_y_cublas, d_y_cublas, bytes_y, cudaMemcpyDeviceToHost));

        // Calculate GFLOPS (2*M*N operations for matrix-vector multiplication)
        float gflops_custom = (2.0f * M * N) / (ms_custom * 1e6);
        float gflops_cublas = (2.0f * M * N) / (ms_cublas * 1e6);
        
        // Performance results
        printf("Custom kernel time: %.3f ms, GFLOPS: %.2f\n", ms_custom, gflops_custom);
        printf("cuBLAS time: %.3f ms, GFLOPS: %.2f\n", ms_cublas, gflops_cublas);
        printf("Speedup (cuBLAS/Custom): %.2fx\n", ms_cublas / ms_custom);

        // Verify correctness
        printf("Verifying correctness... ");
        if (compare_vectors(h_y, h_y_cublas, M)) {
            printf("PASSED\n");
        } else {
            printf("FAILED\n");
        }

        // Cleanup for this size
        cudaFree(d_A);
        cudaFree(d_x);
        cudaFree(d_y);
        cudaFree(d_y_cublas);
        free(h_A);
        free(h_x);
        free(h_y);
        free(h_y_cublas);
    }

    cublasDestroy(handle);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
} 