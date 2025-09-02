// chol_cublas_only.cu
// Build: nvcc -O3 -std=c++17 chol_cublas_only.cu -lcublas

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <cassert>
#include <algorithm>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1);} } while(0)

#define CUBLAS_CHECK(x) do { cublasStatus_t s=(x); if(s!=CUBLAS_STATUS_SUCCESS){ \
  fprintf(stderr,"cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, int(s)); std::exit(1);} } while(0)

// ============================================================================
// CPU Cholesky decomposition (LAPACK-style, column-major)
// A is n×n (column-major). On exit, lower(A) holds L; upper is undefined.
// ============================================================================
void cholesky_cpu(double* A, int n, int lda) {
    for (int j = 0; j < n; ++j) {
        // Compute diagonal element L[j,j]
        double s = A[j + j*lda];
        for (int k = 0; k < j; ++k) {
            double ljk = A[j + k*lda];
            s -= ljk * ljk;
        }
        if (s <= 0.0) {
            // Matrix is not positive definite
            A[j + j*lda] = nan("");
            return;
        }
        A[j + j*lda] = sqrt(s);
        
        // Compute column j below diagonal
        for (int i = j + 1; i < n; ++i) {
            double s = A[i + j*lda];
            for (int k = 0; k < j; ++k) {
                s -= A[i + k*lda] * A[j + k*lda];
            }
            A[i + j*lda] = s / A[j + j*lda];
        }
    }
}

// ============================================================================
// Unblocked, in-place POTF2 for one lower-triangular tile (single CTA)
// A: column-major, lda leading dimension, nTile <= 1024 (one thread per row)
// Writes L into lower triangle. Upper triangle left undefined.
// ============================================================================
__global__ void potf2_lower_unblocked(double* __restrict__ A, int lda, int nTile) {
    int tid = threadIdx.x; // one thread per row (0..nTile-1)

    for (int k = 0; k < nTile; ++k) {
        __syncthreads();

        // compute diagonal l_kk
        if (tid == k) {
            double s = A[k + k*lda];
            #pragma unroll
            for (int j = 0; j < k; ++j) {
                double ljk = A[k + j*lda];
                s -= ljk * ljk;
            }
            if (!(s > 0.0)) {
                // not SPD (or numerical issue)
                A[k + k*lda] = nan("");
            } else {
                A[k + k*lda] = sqrt(s);
            }
        }

        __syncthreads();
        double lkk = A[k + k*lda];

        // below-diagonal column update
        if (tid > k && tid < nTile) {
            double s = A[tid + k*lda];
            #pragma unroll
            for (int j = 0; j < k; ++j)
                s -= A[tid + j*lda] * A[k + j*lda];
            s /= lkk;
            A[tid + k*lda] = s;
        }

        __syncthreads();
    }
}

// ============================================================================
// Blocked Cholesky (lower) using cuBLAS only: TRSM + SYRK
// A is n×n (column-major). On exit, lower(A) holds L; upper is undefined.
// Block algorithm:
//   for k = 0..n-1 step b:
//     1) POTF2 on A[k:k+bk, k:k+bk]   (kernel above)
//     2) TRSM  on panel below: L_ik = A_ik * L_kk^{-T}
//     3) SYRK  trailing update: A_ii = A_ii - L_ik * L_ik^T   (lower only)
// ============================================================================
void cholesky_blocked_cublas(double* dA, int n, int lda, int b,
                             cublasHandle_t blas, cudaStream_t stream) {
    CUBLAS_CHECK(cublasSetStream(blas, stream));

    const double one  =  1.0;
    const double mone = -1.0;

    for (int k = 0; k < n; k += b) {
        const int bk = (k + b <= n) ? b : (n - k);

        // 1) POTF2 on the diagonal block (in place)
        {
            double* Lkk = dA + k + size_t(k)*lda; // bk × bk
            dim3 grid(1), block(bk);
            potf2_lower_unblocked<<<grid, block, 0, stream>>>(Lkk, lda, bk);
            CUDA_CHECK(cudaGetLastError());
        }

        // 2) Panel solve (right-side TRSM with lower, transposed)
        const int m_trail = n - (k + bk);
        if (m_trail > 0) {
            double* Lkk = dA + k + size_t(k)*lda;               // bk × bk
            double* Lik = dA + (k + bk) + size_t(k)*lda;        // m_trail × bk

            // Solve: Lik := Lik * Lkk^{-T}
            CUBLAS_CHECK(cublasDtrsm(
                blas,
                CUBLAS_SIDE_RIGHT,            // X * op(A) = B
                CUBLAS_FILL_MODE_LOWER,       // A is lower
                CUBLAS_OP_T,                  // op(A) = L_kk^T
                CUBLAS_DIAG_NON_UNIT,
                m_trail,                      // rows of B (Lik)
                bk,                           // cols of B
                &one,
                Lkk, lda,                     // A (bk×bk), ld=lda
                Lik, lda));                   // B in/out (m_trail×bk), ld=lda

            // 3) Trailing update on the LOWER triangle only:
            //     A_ii := A_ii - Lik * Lik^T
            double* Aii = dA + (k + bk) + size_t(k + bk)*lda;   // m_trail × m_trail
            CUBLAS_CHECK(cublasDsyrk(
                blas,
                CUBLAS_FILL_MODE_LOWER,       // update lower triangle
                CUBLAS_OP_N,                  // C := alpha*A*A^T + beta*C
                m_trail,                      // n
                bk,                           // k
                &mone,                        // alpha = -1
                Lik, lda,                     // A = Lik
                &one,                         // beta = 1
                Aii, lda));                   // C = Aii
        }
    }
}

// ============================================================================
// Simple SPD generator and driver for sanity checking
// ============================================================================
static void make_spd(std::vector<double>& A, int n, int lda) {
    // A := M*M^T + n*I
    std::mt19937_64 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> M(n*lda, 0.0);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            M[i + j*lda] = nd(rng);

    std::fill(A.begin(), A.end(), 0.0);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            double s = 0.0;
            for (int k = 0; k < n; ++k)
                s += M[i + k*lda] * M[j + k*lda];
            A[i + j*lda] = s;
        }
    for (int i = 0; i < n; ++i) A[i + i*lda] += n;
}

// ============================================================================
// Compare two matrices and compute relative error
// ============================================================================
double compare_matrices(const std::vector<double>& A, const std::vector<double>& B, int n, int lda) {
    double max_diff = 0.0;
    double max_val = 0.0;
    
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            double val = std::abs(A[i + j*lda]);
            double diff = std::abs(A[i + j*lda] - B[i + j*lda]);
            max_val = std::max(max_val, val);
            max_diff = std::max(max_diff, diff);
        }
    }
    
    return (max_val > 0.0) ? max_diff / max_val : 0.0;
}

int main(int argc, char** argv) {
    const int n   = (argc > 1) ? std::atoi(argv[1]) : 1024;
    const int b   = (argc > 2) ? std::atoi(argv[2]) : 128;
    const int lda = n;

    printf("Testing Cholesky decomposition: n=%d, block_size=%d\n", n, b);

    // Generate SPD matrix
    std::vector<double> hA_original(n*lda);
    make_spd(hA_original, n, lda);
    
    // Copy for CPU computation
    std::vector<double> hA_cpu = hA_original;
    
    // Copy for GPU computation
    std::vector<double> hA_gpu = hA_original;

    // CPU Cholesky
    printf("Running CPU Cholesky...\n");
    cholesky_cpu(hA_cpu.data(), n, lda);
    
    // Check CPU result
    bool cpu_ok = true;
    for (int i = 0; i < n; ++i) {
        double lii = hA_cpu[i + i*lda];
        if (!(lii > 0.0) || std::isnan(lii)) { 
            cpu_ok = false; 
            break; 
        }
    }
    printf("CPU Cholesky %s\n", cpu_ok ? "succeeded (diagonal > 0)" : "failed (non-SPD?)");

    // GPU Cholesky
    printf("Running GPU Cholesky...\n");
    double* dA = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, sizeof(double)*n*lda));
    CUDA_CHECK(cudaMemcpy(dA, hA_gpu.data(), sizeof(double)*n*lda, cudaMemcpyHostToDevice));

    cublasHandle_t blas; CUBLAS_CHECK(cublasCreate(&blas));
    cudaStream_t stream; CUDA_CHECK(cudaStreamCreate(&stream));

    cholesky_blocked_cublas(dA, n, lda, b, blas, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaMemcpy(hA_gpu.data(), dA, sizeof(double)*n*lda, cudaMemcpyDeviceToHost));

    // Check GPU result
    bool gpu_ok = true;
    for (int i = 0; i < n; ++i) {
        double lii = hA_gpu[i + i*lda];
        if (!(lii > 0.0) || std::isnan(lii)) { 
            gpu_ok = false; 
            break; 
        }
    }
    printf("GPU Cholesky %s\n", gpu_ok ? "succeeded (diagonal > 0)" : "failed (non-SPD?)");

    // Compare results
    if (cpu_ok && gpu_ok) {
        double rel_error = compare_matrices(hA_cpu, hA_gpu, n, lda);
        printf("Relative error between CPU and GPU: %.2e\n", rel_error);
        
        if (rel_error < 1e-10) {
            printf("✓ Results match within numerical precision\n");
        } else if (rel_error < 1e-6) {
            printf("⚠ Results are close but may have numerical differences\n");
        } else {
            printf("✗ Results differ significantly - possible implementation error\n");
        }
    } else {
        printf("Cannot compare results - one or both implementations failed\n");
    }

    // Cleanup
    CUDA_CHECK(cudaFree(dA));
    CUBLAS_CHECK(cublasDestroy(blas));
    CUDA_CHECK(cudaStreamDestroy(stream));
    
    return (cpu_ok && gpu_ok) ? 0 : 1;
}
