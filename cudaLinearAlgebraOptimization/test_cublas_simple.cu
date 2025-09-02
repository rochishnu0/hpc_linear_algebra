#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

#define CHECK_CUBLAS(call) \
    do { \
        cublasStatus_t status = call; \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            fprintf(stderr, "cuBLAS error at %s:%d - %d\n", __FILE__, __LINE__, status); \
            exit(1); \
        } \
    } while(0)

void fill_matrix(double* matrix, int rows, int cols) {
    for (int i = 0; i < rows * cols; ++i) {
        matrix[i] = (double)(i + 1) / 100.0;
    }
}

void print_matrix(const char* name, const double* matrix, int rows, int cols) {
    printf("%s (%dx%d):\n", name, rows, cols);
    for (int i = 0; i < std::min(rows, 4); ++i) {
        for (int j = 0; j < std::min(cols, 4); ++j) {
            printf("%8.3f ", matrix[i + j * rows]); // Column-major access
        }
        printf("\n");
    }
    printf("\n");
}

void cpu_dgemm(int M, int N, int K, double alpha, const double* A, const double* B, double beta, double* C) {
    // Column-major implementation
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < M; ++i) {
            double sum = 0.0;
            for (int k = 0; k < K; ++k) {
                sum += A[i + k * M] * B[k + j * K];
            }
            C[i + j * M] = alpha * sum + beta * C[i + j * M];
        }
    }
}

int main() {
    const int M = 4, N = 4, K = 4;
    const double alpha = 1.0, beta = 0.0;
    
    printf("Testing cuBLAS DGEMM with %dx%dx%d matrices\n", M, N, K);
    
    // Allocate host memory (column-major)
    double *h_A = (double*)malloc(M * K * sizeof(double));
    double *h_B = (double*)malloc(K * N * sizeof(double));
    double *h_C_cublas = (double*)malloc(M * N * sizeof(double));
    double *h_C_cpu = (double*)malloc(M * N * sizeof(double));
    
    // Fill matrices
    fill_matrix(h_A, M, K);
    fill_matrix(h_B, K, N);
    
    // Initialize result matrices
    for (int i = 0; i < M * N; ++i) {
        h_C_cublas[i] = 0.0;
        h_C_cpu[i] = 0.0;
    }
    
    // Print input matrices
    print_matrix("A", h_A, M, K);
    print_matrix("B", h_B, K, N);
    
    // Compute CPU reference
    cpu_dgemm(M, N, K, alpha, h_A, h_B, beta, h_C_cpu);
    print_matrix("C (CPU)", h_C_cpu, M, N);
    
    // Allocate device memory
    double *d_A, *d_B, *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, M * K * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_B, K * N * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_C, M * N * sizeof(double)));
    
    // Copy to device
    CHECK_CUDA(cudaMemcpy(d_A, h_A, M * K * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B, K * N * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_C, h_C_cublas, M * N * sizeof(double), cudaMemcpyHostToDevice));
    
    // Create cuBLAS handle
    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));
    
    // cuBLAS DGEMM call
    printf("cuBLAS call: cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, %d, %d, %d, &alpha, A, %d, B, %d, &beta, C, %d)\n", 
           M, N, K, M, K, M);
    
    CHECK_CUBLAS(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha, d_A, M, d_B, K, &beta, d_C, M));
    
    // Copy result back
    CHECK_CUDA(cudaMemcpy(h_C_cublas, d_C, M * N * sizeof(double), cudaMemcpyDeviceToHost));
    print_matrix("C (cuBLAS)", h_C_cublas, M, N);
    
    // Compare results
    bool match = true;
    for (int i = 0; i < M * N; ++i) {
        if (fabs(h_C_cublas[i] - h_C_cpu[i]) > 1e-10) {
            printf("Mismatch at index %d: CPU=%.15e, cuBLAS=%.15e, diff=%.15e\n", 
                   i, h_C_cpu[i], h_C_cublas[i], fabs(h_C_cublas[i] - h_C_cpu[i]));
            match = false;
        }
    }
    printf("Results match: %s\n", match ? "YES" : "NO");
    
    // Cleanup
    cublasDestroy(handle);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C_cublas);
    free(h_C_cpu);
    
    return 0;
} 