#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>
#include <algorithm>
#include <petscksp.h>
#include <random>
#include <ctime>

// Error checking macro for CUDA
#define CUDA_CHECK(err) do { \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error: %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

// Error checking macro for PETSc
#define PETSC_CHECK(err) do { \
    if (err != 0) { \
        fprintf(stderr, "PETSc Error: %d at %s:%d\n", err, __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

// CUDA Kernel for sliding window band LU factorization
__global__ void dgbtrf_sliding_window_kernel(int n, int kl, int ku, double** A_array, int lda, int** piv_array, int* info, int batch_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    double* A = A_array[batch_idx];
    int* piv = piv_array[batch_idx];
    int kv = kl + ku;
    const int nb = 16;  // Blocking size (reduced from 32)

    // Shared memory for sliding window
    extern __shared__ double s_A[];
    int s_lda = kv + kl + 1;  // Number of rows in band storage
    
    int tid = threadIdx.x;
    int ju = 0;  // Update bound

    // Process matrix in blocks of nb columns
    for (int j = 0; j < n; j += nb) {
        int nb_local = min(nb, n - j);
        
        // Load current block into shared memory
        // Factor window: nb columns being factorized
        // Update window: up to kv additional columns affected by pivoting
        for (int col = j; col < min(j + nb_local + kv, n); col++) {
            for (int row = tid; row < s_lda; row += blockDim.x) {
                int global_row = max(0, col - ku) + row;
                if (global_row < n) {
                    int offset = global_row - col + ku;
                    if (offset >= 0 && offset < lda) {
                        s_A[row * (nb + kv + 1) + (col - j)] = A[offset * lda + col];
                    } else {
                        s_A[row * (nb + kv + 1) + (col - j)] = 0.0;
                    }
                } else {
                    s_A[row * (nb + kv + 1) + (col - j)] = 0.0;
                }
            }
        }
        __syncthreads();

        // Debug: Print shared memory window for column 6 if it's in this block
        if (batch_idx == 0 && tid == 0 && j <= 6 && 6 < j + nb_local + kv) {
            printf("[GPU][FACT] Shared memory window for column 6 (j=%d, nb_local=%d):\n", j, nb_local);
            printf("[GPU][FACT] Column 6 is at index %d in shared memory\n", 6 - j);
            for (int row = 0; row < s_lda; row++) {
                double val = s_A[row * (nb + kv + 1) + (6 - j)];
                printf("[GPU][FACT] s_A[%d][%d] = %e\n", row, 6 - j, val);
            }
        }

        // Factorize current block
        for (int jj = j; jj < j + nb_local; jj++) {
            // Length of current column
            int km = 1 + min(kl, n - jj - 1);
            
            // Debug: Print shared memory layout for column jj
            if (batch_idx == 0 && tid == 0 && jj == 6) {
                printf("[GPU][FACT] Column 6 pivot search - km=%d\n", km);
                printf("[GPU][FACT] Shared memory layout for column 6:\n");
                for (int row = 0; row < s_lda; row++) {
                    double val = s_A[row * (nb + kv + 1) + (6 - j)];
                    printf("[GPU][FACT] s_A[%d][%d] = %e\n", row, 6 - j, val);
                }
            }
            
            // Find pivot (IAMAX) - search in the band for this column
            // For column jj, the band elements are in rows 0 to min(kl, n-jj-1)
            int pivot_idx = jj;
            double pivot_val = fabs(s_A[0 * (nb + kv + 1) + (jj - j)]); // First element in band
            
            // Debug: Print the first element being checked
            if (batch_idx == 0 && tid == 0 && jj == 6) {
                printf("[GPU][FACT] Column 6 first element: s_A[0][%d] = %e\n", jj - j, s_A[0 * (nb + kv + 1) + (jj - j)]);
            }
            
            for (int i = 1; i < km; i++) {
                double val = fabs(s_A[i * (nb + kv + 1) + (jj - j)]);
                
                // Debug: Print each element being checked
                if (batch_idx == 0 && tid == 0 && jj == 6) {
                    printf("[GPU][FACT] Column 6 checking: s_A[%d][%d] = %e\n", i, jj - j, s_A[i * (nb + kv + 1) + (jj - j)]);
                }
                
                if (val > pivot_val) {
                    pivot_val = val;
                    pivot_idx = jj + i; // Global row index
                }
            }
            piv[jj] = pivot_idx;

            // Debug: Print pivot information
            if (batch_idx == 0 && tid == 0) {
                printf("[GPU][FACT] Column %d: pivot_idx=%d, pivot_val=%e\n", jj, pivot_idx, pivot_val);
            }

            if (pivot_val < 1e-15) {
                printf("[GPU][FACT] Zero pivot detected at column %d, pivot_val=%e\n", jj, pivot_val);
                info[batch_idx] = jj + 1;
                return;
            }

            // Update ju (GET_UPDATE_BOUND)
            ju = max(ju, min(jj + ku + (pivot_idx - jj), n - 1));

            // Swap rows if needed (SWAP)
            if (pivot_idx != jj) {
                // For banded storage, we need to swap the band elements within this column
                // The pivot is at position (pivot_idx - jj) in the band for column jj
                int pivot_band_pos = pivot_idx - jj;
                if (pivot_band_pos > 0 && pivot_band_pos < km) {
                    // Swap the first element (row jj) with the pivot element
                    double tmp = s_A[0 * (nb + kv + 1) + (jj - j)];
                    s_A[0 * (nb + kv + 1) + (jj - j)] = s_A[pivot_band_pos * (nb + kv + 1) + (jj - j)];
                    s_A[pivot_band_pos * (nb + kv + 1) + (jj - j)] = tmp;
                }
            }

            // Scale column (SCAL)
            double pivot = s_A[0 * (nb + kv + 1) + (jj - j)]; // Use the first element in band (the pivot we found)
            for (int i = 1; i < km; i++) {
                if (tid == 0) {
                    s_A[i * (nb + kv + 1) + (jj - j)] /= pivot;
                }
            }

            // Rank-1 update (RANK_ONE_UPDATE)
            for (int k = jj + 1; k <= min(ju - j, nb + kv); k++) {
                double a = s_A[0 * (nb + kv + 1) + k]; // Use the first element in band for column k
                for (int i = 1; i < km; i++) {
                    if (tid == 0) {
                        s_A[i * (nb + kv + 1) + k] -= s_A[i * (nb + kv + 1) + (jj - j)] * a;
                    }
                }
            }
            __syncthreads();
            
            // Debug: Print diagonal element after processing column jj
            if (batch_idx == 0 && tid == 0 && jj < 10) {
                printf("[GPU][FACT] After column %d: diagonal A[%d,%d] = %e\n", jj, jj, jj, s_A[(jj - j) * (nb + kv + 1) + (jj - j)]);
            }
        }

        // Write back to global memory
        for (int col = j; col < min(j + nb_local + kv, n); col++) {
            for (int row = tid; row < s_lda; row += blockDim.x) {
                int global_row = max(0, col - ku) + row;
                if (global_row < n) {
                    int offset = global_row - col + ku;
                    if (offset >= 0 && offset < lda) {
                        A[offset * lda + col] = s_A[row * (nb + kv + 1) + (col - j)];
                    }
                }
            }
        }
        __syncthreads();
    }

    info[batch_idx] = 0;
    
    // Debug: Print diagonal elements after factorization
    if (batch_idx == 0 && tid == 0) {
        printf("[GPU][FACT] Diagonal elements after factorization:\n");
        for (int i = 0; i < min(10, n); i++) {
            int offset = ku;  // Diagonal is at offset ku in banded storage
            double diag = A[offset * lda + i];
            printf("[GPU][FACT] A[%d,%d] = %e\n", i, i, diag);
        }
    }
}

// CUDA Kernel for band triangular solve using sliding window
__global__ void dgbtrs_sliding_window_kernel(char trans, int n, int kl, int ku, int nrhs, double** A_array, int lda, int** piv_array, double** B_array, int ldb, int* info, int batch_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    double* A = A_array[batch_idx];
    double* B = B_array[batch_idx];
    int* piv = piv_array[batch_idx];
    int kv = kl + ku;
    const int nb = 8;  // Blocking size for solve (reduced from 16)

    // Shared memory for sliding window
    extern __shared__ double s_data[];
    double* s_B = s_data;
    double* s_L = s_data + (nb + kl);  // For forward solve
    double* s_U = s_data + (nb + kv);  // For backward solve
    
    int tid = threadIdx.x;

    if (trans == 'N') {
        // Forward solve (L * y = b) using sliding window
        for (int j = 0; j < n; j += nb) {
            int nb_local = min(nb, n - j);
            
            // Debug: Print all diagonal values for this block
            if (batch_idx == 0 && tid == 0) {
                printf("[GPU][FWD] Processing block j=%d to %d (nb_local=%d)\n", j, j + nb_local - 1, nb_local);
                printf("[GPU][FWD] Diagonal values in global memory for this block:\n");
                for (int col = j; col < j + nb_local; col++) {
                    int offset = ku;  // Diagonal is at offset ku in banded storage
                    double diag = A[offset * lda + col];
                    printf("[GPU][FWD] Global A[%d,%d] = %e\n", col, col, diag);
                }
            }
            
            // Load RHS elements into shared memory
            for (int i = tid; i < nb_local + kl; i += blockDim.x) {
                if (i >= nb + kl) {
                    printf("[GPU][FWD] OOB s_B load: i=%d nb+kl=%d\n", i, nb+kl);
                    info[batch_idx] = -1001;
                    return;
                }
                if (j + i < n) {
                    s_B[i] = B[j + i];
                } else {
                    s_B[i] = 0.0;
                }
            }
            
            // Load L factor columns into shared memory
            for (int col = j; col < j + nb_local; col++) {
                for (int row = tid; row < kl + 1; row += blockDim.x) {
                    int global_row = col + row;
                    int sL_idx = row * nb + (col - j);
                    if (sL_idx >= (nb * (kl + 1))) {
                        printf("[GPU][FWD] OOB s_L load: sL_idx=%d nb=%d kl=%d\n", sL_idx, nb, kl);
                        info[batch_idx] = -1002;
                        return;
                    }
                    if (global_row < n) {
                        int offset = row + ku;
                        if (offset >= 0 && offset < lda) {
                            s_L[sL_idx] = A[offset * lda + col];
                            // Debug: Print diagonal loading for all columns in this block
                            if (batch_idx == 0 && tid == 0 && row == 0) {
                                printf("[GPU][FWD] Loading L diagonal: col=%d, row=%d, global_row=%d, offset=%d, A[%d,%d]=%e -> s_L[%d]=%e\n", 
                                       col, row, global_row, offset, offset, col, A[offset * lda + col], sL_idx, s_L[sL_idx]);
                            }
                        } else {
                            s_L[sL_idx] = 0.0;
                        }
                    }
                }
            }
            __syncthreads();
            
            // Debug: Print all diagonal values in shared memory for this block
            if (batch_idx == 0 && tid == 0) {
                printf("[GPU][FWD] Diagonal values in shared memory for this block:\n");
                for (int col = j; col < j + nb_local; col++) {
                    int sL_diag = 0 * nb + (col - j);  // Diagonal is at row 0
                    double diag = s_L[sL_diag];
                    printf("[GPU][FWD] Shared s_L[%d] (col=%d) = %e\n", sL_diag, col, diag);
                }
            }

            // Apply pivots and rank-1 updates for current block
            for (int jj = j; jj < j + nb_local; jj++) {
                int jj_idx = jj - j;
                if (jj_idx >= nb_local + kl) {
                    printf("[GPU][FWD] OOB s_B pivot: jj_idx=%d nb_local+kl=%d\n", jj_idx, nb_local+kl);
                    info[batch_idx] = -1003;
                    return;
                }
                if (piv[jj] != jj) {
                    int piv_idx = piv[jj] - j;
                    if (piv_idx < 0 || piv_idx >= nb_local + kl) {
                        printf("[GPU][FWD] OOB s_B pivot swap: piv_idx=%d nb_local+kl=%d\n", piv_idx, nb_local+kl);
                        info[batch_idx] = -1004;
                        return;
                    }
                    double tmp = s_B[jj_idx];
                    s_B[jj_idx] = s_B[piv_idx];
                    s_B[piv_idx] = tmp;
                }
                
                // Debug: Print diagonal value for all rows being processed
                if (batch_idx == 0 && tid == 0) {
                    int sL_diag = 0 * nb + (jj - j);
                    double diag = s_L[sL_diag];
                    printf("[GPU][FWD] Forward solve: jj=%d, sL_diag=%d, diag=%e\n", jj, sL_diag, diag);
                }
                
                // Rank-1 update
                for (int i = jj + 1; i < min(jj + kl + 1, n); i++) {
                    int sB_idx = i - j;
                    int sL_idx = (i - jj) * nb + (jj - j);
                    if (sB_idx < 0 || sB_idx >= nb_local + kl) {
                        printf("[GPU][FWD] OOB s_B update: sB_idx=%d nb_local+kl=%d\n", sB_idx, nb_local+kl);
                        info[batch_idx] = -1005;
                        return;
                    }
                    if (sL_idx < 0 || sL_idx >= (nb * (kl + 1))) {
                        printf("[GPU][FWD] OOB s_L update: sL_idx=%d nb=%d kl=%d\n", sL_idx, nb, kl);
                        info[batch_idx] = -1006;
                        return;
                    }
                    s_B[sB_idx] -= s_L[sL_idx] * s_B[jj_idx];
                }
            }
            __syncthreads();

            // Write back solved elements
            for (int i = tid; i < nb_local; i += blockDim.x) {
                if (i >= nb_local) {
                    printf("[GPU][FWD] OOB writeback: i=%d nb_local=%d\n", i, nb_local);
                    info[batch_idx] = -1007;
                    return;
                }
                if (j + i < n) {
                    B[j + i] = s_B[i];
                }
            }
            // Shift remaining elements up for next iteration
            for (int i = tid; i < kl; i += blockDim.x) {
                if (i >= kl) {
                    printf("[GPU][FWD] OOB shift: i=%d kl=%d\n", i, kl);
                    info[batch_idx] = -1008;
                    return;
                }
                if (j + nb_local + i < n) {
                    s_B[i] = s_B[nb_local + i];
                }
            }
            __syncthreads();
        }

        // Backward solve (U * x = y) using sliding window
        for (int j = n - 1; j >= 0; j -= nb) {
            int nb_local = min(nb, j + 1);
            int block_start = j - nb_local + 1;
            
            // Debug: Print all diagonal values for this block
            if (batch_idx == 0 && tid == 0) {
                printf("[GPU][BWD] Processing block j=%d to %d (nb_local=%d)\n", j, block_start, nb_local);
                printf("[GPU][BWD] Diagonal values in global memory for this block:\n");
                for (int col = block_start; col <= j; col++) {
                    int offset = ku;  // Diagonal is at offset ku in banded storage
                    double diag = A[offset * lda + col];
                    printf("[GPU][BWD] Global A[%d,%d] = %e\n", col, col, diag);
                }
            }
            
            // Load RHS elements into shared memory
            for (int i = tid; i < nb_local + kv; i += blockDim.x) {
                if (i >= nb + kv) {
                    printf("[GPU][BWD] OOB s_B load: i=%d nb+kv=%d\n", i, nb+kv);
                    info[batch_idx] = -2001;
                    return;
                }
                if (j + i < n) {
                    s_B[i] = B[j + i];
                } else {
                    s_B[i] = 0.0;
                }
            }
            // Load U factor columns into shared memory
            for (int col = block_start; col <= j; col++) {
                for (int row = tid; row < kv + 1; row += blockDim.x) {
                    int band = row;
                    int global_row = col - (ku - band); // i = col - (ku - band)
                    int offset = band;
                    if (global_row >= 0 && global_row < n && offset >= 0 && offset < lda) {
                        s_U[band * nb_local + (col - block_start)] = A[offset * lda + col];
                        // Debug: Print diagonal loading for all columns in this block
                        if (batch_idx == 0 && tid == 0 && band == ku) {
                            printf("[GPU][BWD] Loading U diagonal: col=%d, band=%d, global_row=%d, offset=%d, A[%d,%d]=%e -> s_U[%d]=%e\n", 
                                   col, band, global_row, offset, offset, col, A[offset * lda + col], 
                                   band * nb_local + (col - block_start), s_U[band * nb_local + (col - block_start)]);
                        }
                    } else {
                        s_U[band * nb_local + (col - block_start)] = 0.0;
                    }
                }
            }
            __syncthreads();
            
            // Debug: Print all diagonal values in shared memory for this block
            if (batch_idx == 0 && tid == 0) {
                printf("[GPU][BWD] Diagonal values in shared memory for this block:\n");
                for (int col = block_start; col <= j; col++) {
                    int sU_diag = ku * nb_local + (col - block_start);
                    double diag = s_U[sU_diag];
                    printf("[GPU][BWD] Shared s_U[%d] (col=%d) = %e\n", sU_diag, col, diag);
                }
            }
            
            // Backward solve for current block
            for (int jj = j; jj >= block_start; jj--) {
                int jj_idx = jj - block_start;
                int sU_diag = ku * nb_local + (jj - block_start); // Diagonal is at band index ku
                if (sU_diag < 0 || sU_diag >= (nb_local * (kv + 1))) {
                    printf("[GPU][BWD] OOB s_U diag: sU_diag=%d nb_local=%d kv=%d\n", sU_diag, nb_local, kv);
                    info[batch_idx] = -2003;
                    return;
                }
                double u_jj = s_U[sU_diag];
                // Debug: Print diagonal value for all rows being processed
                if (batch_idx == 0 && tid == 0) {
                    printf("[GPU][BWD] Backward solve: jj=%d, sU_diag=%d, u_jj=%e\n", jj, sU_diag, u_jj);
                }
                if (fabs(u_jj) < 1e-15) {
                    printf("[GPU][BWD] Division by zero at row %d, u_jj=%e\n", jj, u_jj);
                    info[batch_idx] = jj + 1;
                    return;
                }
                if (jj_idx < 0 || jj_idx >= nb_local + kv) {
                    printf("[GPU][BWD] OOB s_B diag: jj_idx=%d nb_local+kv=%d\n", jj_idx, nb_local+kv);
                    info[batch_idx] = -2004;
                    return;
                }
                s_B[jj_idx] /= u_jj;
                // Update remaining elements
                for (int i = jj - 1; i >= max(block_start, jj - kv); i--) {
                    int sB_idx = i - block_start;
                    int band = ku - (jj - i);
                    int sU_idx = band * nb_local + (jj - block_start); // band index * nb_local + col
                    if (jj - i >= 0 && jj - i <= ku) {
                        if (sB_idx < 0 || sB_idx >= nb_local + kv) {
                            printf("[GPU][BWD] OOB s_B update: sB_idx=%d nb_local+kv=%d\n", sB_idx, nb_local+kv);
                            info[batch_idx] = -2005;
                            return;
                        }
                        if (sU_idx < 0 || sU_idx >= (nb_local * (kv + 1))) {
                            printf("[GPU][BWD] OOB s_U update: sU_idx=%d nb_local=%d kv=%d\n", sU_idx, nb_local, kv);
                            info[batch_idx] = -2006;
                            return;
                        }
                        s_B[sB_idx] -= s_U[sU_idx] * s_B[jj_idx];
                    }
                }
            }
            __syncthreads();
            // Write back solved elements
            for (int i = tid; i < nb_local; i += blockDim.x) {
                if (i >= nb_local) {
                    printf("[GPU][BWD] OOB writeback: i=%d nb_local=%d\n", i, nb_local);
                    info[batch_idx] = -2007;
                    return;
                }
                if (j + i < n) {
                    B[j + i] = s_B[i];
                }
            }
            // Shift remaining elements down for next iteration
            for (int i = tid; i < kv; i += blockDim.x) {
                if (i >= kv) {
                    printf("[GPU][BWD] OOB shift: i=%d kv=%d\n", i, kv);
                    info[batch_idx] = -2008;
                    return;
                }
                if (j - kv + i >= 0) {
                    s_B[nb_local + i] = s_B[i];
                }
            }
            __syncthreads();
        }
    }
}

// CUDA top-level API
extern "C" void dgbsv_batch(int n, int kl, int ku, int nrhs, double** A_array, int lda, int** piv_array, double** B_array, int ldb, int* info, int batch_size, cudaStream_t stream) {
    printf("dgbsv_batch: n=%d, kl=%d, ku=%d, nrhs=%d, lda=%d, ldb=%d, batch_size=%d\n", n, kl, ku, nrhs, lda, ldb, batch_size);
    
    // Parameter validation
    if (n <= 0 || kl < 0 || ku < 0 || nrhs <= 0 || lda <= 0 || ldb <= 0 || batch_size <= 0) {
        printf("Error: Invalid parameters in dgbsv_batch\n");
        return;
    }
    
    int kv = kl + ku;
    
    if (n <= 64 && nrhs == 1) {
        // Fused kernel for small matrices (not implemented yet)
        printf("Using fused kernel (not implemented)\n");
        // For now, fall through to sliding window
    }
    
    // Sliding window implementation (recommended for most cases)
    int threads_per_block = max(kl + 1, 32);  // Minimum kl + 1 threads per matrix
    dim3 blocks(batch_size);
    
    // Shared memory size for factorization: (kv + nb + 1) * (kv + kl + 1) * sizeof(double)
    const int nb_fact = 16;  // Reduced from 32
    size_t shared_mem_size_fact = (kv + nb_fact + 1) * (kv + kl + 1) * sizeof(double);
    
    // Shared memory size for solve: max((nb + kl) + nb * (kl + 1), (nb + kv) + nb * (kv + 1)) * sizeof(double)
    const int nb_solve = 8;  // Reduced from 16
    size_t shared_mem_size_solve = max((nb_solve + kl) + nb_solve * (kl + 1), 
                                      (nb_solve + kv) + nb_solve * (kv + 1)) * sizeof(double);
    
    printf("Launching sliding window factorization kernel with %d blocks, %d threads/block, %zu bytes shared memory\n", 
           blocks.x, threads_per_block, shared_mem_size_fact);
    dgbtrf_sliding_window_kernel<<<blocks, threads_per_block, shared_mem_size_fact, stream>>>(n, kl, ku, A_array, lda, piv_array, info, batch_size);
    CUDA_CHECK(cudaGetLastError());

    printf("Launching sliding window solve kernel with %d blocks, %d threads/block, %zu bytes shared memory\n", 
           blocks.x, threads_per_block, shared_mem_size_solve);
    dgbtrs_sliding_window_kernel<<<blocks, threads_per_block, shared_mem_size_solve, stream>>>('N', n, kl, ku, nrhs, A_array, lda, piv_array, B_array, ldb, info, batch_size);
    CUDA_CHECK(cudaGetLastError());
}

// PETSc-based CPU solver
void petsc_band_solve(int n, int kl, int ku, double* A, int lda, double* B, int ldb, int batch_size, int* info) {
    PetscInitializeNoArguments();

    for (int batch_idx = 0; batch_idx < batch_size; batch_idx++) {
        Mat Amat;
        Vec x, b;
        KSP ksp;
        PC pc;

        // Create matrix with banded storage
        PETSC_CHECK(MatCreate(PETSC_COMM_WORLD, &Amat));
        PETSC_CHECK(MatSetSizes(Amat, PETSC_DECIDE, PETSC_DECIDE, n, n));
        PETSC_CHECK(MatSetType(Amat, MATBAIJ));
        PETSC_CHECK(MatSeqBAIJSetPreallocation(Amat, 1, kl + ku + 1, NULL));

        // Fill matrix
        for (int j = 0; j < n; j++) {
            int row_start = MAX(0, j - ku);
            int row_end = MIN(n, j + kl + 1);
            for (int i = row_start; i < row_end; i++) {
                int offset = i - (j - ku);
                if (offset >= 0 && offset < lda) {
                    PetscScalar val = A[batch_idx * lda * n + offset * lda + j];
                    PETSC_CHECK(MatSetValue(Amat, i, j, val, INSERT_VALUES));
                }
            }
        }
        PETSC_CHECK(MatAssemblyBegin(Amat, MAT_FINAL_ASSEMBLY));
        PETSC_CHECK(MatAssemblyEnd(Amat, MAT_FINAL_ASSEMBLY));

        // Create vectors
        PETSC_CHECK(VecCreate(PETSC_COMM_WORLD, &b));
        PETSC_CHECK(VecSetSizes(b, PETSC_DECIDE, n));
        PETSC_CHECK(VecSetFromOptions(b));
        PETSC_CHECK(VecDuplicate(b, &x));

        // Set RHS
        for (int i = 0; i < n; i++) {
            PETSC_CHECK(VecSetValue(b, i, B[batch_idx * ldb + i], INSERT_VALUES));
        }
        PETSC_CHECK(VecAssemblyBegin(b));
        PETSC_CHECK(VecAssemblyEnd(b));

        // Setup solver
        PETSC_CHECK(KSPCreate(PETSC_COMM_WORLD, &ksp));
        PETSC_CHECK(KSPSetOperators(ksp, Amat, Amat));
        PETSC_CHECK(KSPGetPC(ksp, &pc));
        PETSC_CHECK(PCSetType(pc, PCLU));
        PETSC_CHECK(KSPSetType(ksp, KSPPREONLY));
        PETSC_CHECK(KSPSetFromOptions(ksp));

        // Solve
        PETSC_CHECK(KSPSolve(ksp, b, x));

        // Extract solution
        const PetscScalar* x_array;
        PETSC_CHECK(VecGetArrayRead(x, &x_array));
        for (int i = 0; i < n; i++) {
            B[batch_idx * ldb + i] = x_array[i];
        }
        PETSC_CHECK(VecRestoreArrayRead(x, &x_array));

        // Check for convergence
        KSPConvergedReason reason;
        PETSC_CHECK(KSPGetConvergedReason(ksp, &reason));
        info[batch_idx] = (reason < 0) ? -1 : 0;

        // Cleanup
        PETSC_CHECK(KSPDestroy(&ksp));
        PETSC_CHECK(VecDestroy(&x));
        PETSC_CHECK(VecDestroy(&b));
        PETSC_CHECK(MatDestroy(&Amat));
    }

    PetscFinalize();
}

// Test harness to compare GPU and CPU solutions
int main() {
    // Parameters
    const int n = 16;        // Matrix size (increased for testing)
    const int kl = 1;         // Lower bandwidth (reduced from 2)
    const int ku = 1;         // Upper bandwidth (reduced from 3)
    const int batch_size = 1; // Number of matrices (just one for debugging)
    const int nrhs = 1;       // Number of right-hand sides
    const int lda = kl + ku + 1; // Leading dimension for band storage
    const int ldb = n;        // Leading dimension for RHS
    const double tol = 1e-10; // Tolerance for comparison

    // Initialize random number generator
    std::mt19937 rng(static_cast<unsigned>(time(0)));
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    // Allocate host memory
    double** h_A_array = new double*[batch_size];
    double** h_B_array = new double*[batch_size];
    double** h_B_cpu = new double*[batch_size];
    int** h_piv_array = new int*[batch_size];
    int* h_info = new int[batch_size];
    int* h_info_cpu = new int[batch_size];
    double* h_A = new double[batch_size * n * lda];
    double* h_B = new double[batch_size * n];
    double* h_B_cpu_data = new double[batch_size * n];
    int* h_piv = new int[batch_size * n];

    // Initialize data
    for (int i = 0; i < batch_size; i++) {
        h_A_array[i] = h_A + i * n * lda;
        h_B_array[i] = h_B + i * n;
        h_B_cpu[i] = h_B_cpu_data + i * n;
        h_piv_array[i] = h_piv + i * n;
        h_info[i] = 0;
        h_info_cpu[i] = 0;

        // Fill banded matrix (LAPACK band storage)
        for (int j = 0; j < n; j++) {
            int row_start = MAX(0, j - ku);
            int row_end = MIN(n, j + kl + 1);
            for (int r = 0; r < lda; r++) {
                h_A[i * n * lda + r * lda + j] = 0.0; // Initialize to zero
            }
            for (int r = row_start; r < row_end; r++) {
                int offset = r - (j - ku);
                if (offset >= 0 && offset < lda) {
                    h_A[i * n * lda + offset * lda + j] = dist(rng);
                }
            }
        }
        // Fill RHS
        for (int j = 0; j < n; j++) {
            h_B[i * n + j] = dist(rng);
            h_B_cpu_data[i * n + j] = h_B[i * n + j]; // Copy for CPU solver
        }
    }

    // Print banded matrix band for column 6 before factorization
    printf("\n[DEBUG] Banded matrix band for column 6 before factorization:\n");
    for (int r = 0; r < lda; r++) {
        printf("A[%d,6] = % .6e\n", r, h_A[r * lda + 6]);
    }

    // Allocate device memory
    double** d_A_array;
    double** d_B_array;
    int** d_piv_array;
    int* d_info;
    CUDA_CHECK(cudaMalloc(&d_A_array, batch_size * sizeof(double*)));
    CUDA_CHECK(cudaMalloc(&d_B_array, batch_size * sizeof(double*)));
    CUDA_CHECK(cudaMalloc(&d_piv_array, batch_size * sizeof(int*)));
    CUDA_CHECK(cudaMalloc(&d_info, batch_size * sizeof(int)));
    double* d_A;
    double* d_B;
    int* d_piv;
    CUDA_CHECK(cudaMalloc(&d_A, batch_size * n * lda * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_B, batch_size * n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_piv, batch_size * n * sizeof(int)));

    // Copy data to device
    CUDA_CHECK(cudaMemcpy(d_A, h_A, batch_size * n * lda * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, batch_size * n * sizeof(double), cudaMemcpyHostToDevice));
    double* h_d_A_array[batch_size];
    double* h_d_B_array[batch_size];
    int* h_d_piv_array[batch_size];
    for (int i = 0; i < batch_size; i++) {
        h_d_A_array[i] = d_A + i * n * lda;
        h_d_B_array[i] = d_B + i * n;
        h_d_piv_array[i] = d_piv + i * n;
    }
    CUDA_CHECK(cudaMemcpy(d_A_array, h_d_A_array, batch_size * sizeof(double*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B_array, h_d_B_array, batch_size * sizeof(double*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_piv_array, h_d_piv_array, batch_size * sizeof(int*), cudaMemcpyHostToDevice));

    // Create CUDA stream
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Run GPU solver
    printf("Starting GPU solver...\n");
    dgbsv_batch(n, kl, ku, nrhs, d_A_array, lda, d_piv_array, d_B_array, ldb, d_info, batch_size, stream);
    printf("GPU solver kernel launched, synchronizing...\n");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    printf("GPU solver completed.\n");

    // Debug: Print diagonal elements after factorization
    printf("Checking diagonal elements after factorization...\n");
    double* h_A_debug = new double[batch_size * n * lda];
    CUDA_CHECK(cudaMemcpy(h_A_debug, d_A, batch_size * n * lda * sizeof(double), cudaMemcpyDeviceToHost));
    for (int i = 0; i < min(10, n); i++) {
        int offset = ku;  // Diagonal is at offset ku in banded storage
        double diag = h_A_debug[offset * lda + i];
        printf("[HOST] After factorization: A[%d,%d] = %e\n", i, i, diag);
    }
    
    // Print full banded matrix after GPU factorization
    printf("\nGPU banded matrix after factorization:\n");
    for (int r = 0; r < lda; r++) {
        printf("Row %d: ", r);
        for (int c = 0; c < n; c++) {
            double val = h_A_debug[r * lda + c];
            printf("%8.3e ", val);
        }
        printf("\n");
    }
    delete[] h_A_debug;

    // Copy GPU results back
    printf("Copying GPU results back to host...\n");
    CUDA_CHECK(cudaMemcpy(h_B, d_B, batch_size * n * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_info, d_info, batch_size * sizeof(int), cudaMemcpyDeviceToHost));
    printf("GPU results copied successfully.\n");

    // Print info array for debugging
    printf("GPU info array after kernel run:\n");
    for (int i = 0; i < batch_size; i++) {
        printf("  h_info[%d] = %d\n", i, h_info[i]);
    }

    // Run CPU solver
    petsc_band_solve(n, kl, ku, h_A, lda, h_B_cpu_data, ldb, batch_size, h_info_cpu);

    // Print original matrix for comparison
    printf("\nOriginal banded matrix (before factorization):\n");
    for (int r = 0; r < lda; r++) {
        printf("Row %d: ", r);
        for (int c = 0; c < n; c++) {
            double val = h_A[r * lda + c];
            printf("%8.3e ", val);
        }
        printf("\n");
    }

    // Compare solutions
    bool all_correct = true;
    for (int i = 0; i < batch_size; i++) {
        if (h_info[i] != 0 || h_info_cpu[i] != 0) {
            printf("Batch %d failed: GPU info=%d, CPU info=%d\n", i, h_info[i], h_info_cpu[i]);
            all_correct = false;
            continue;
        }
        double max_diff = 0.0;
        for (int j = 0; j < n; j++) {
            double diff = fabs(h_B[i * n + j] - h_B_cpu_data[i * n + j]);
            max_diff = MAX(max_diff, diff);
        }
        if (max_diff > tol) {
            printf("Batch %d: Solutions differ, max_diff=%e\n", i, max_diff);
            all_correct = false;
        }
    }
    printf("Verification: %s\n", all_correct ? "All solutions match within tolerance" : "Some solutions differ");

    // Cleanup
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_piv));
    CUDA_CHECK(cudaFree(d_A_array));
    CUDA_CHECK(cudaFree(d_B_array));
    CUDA_CHECK(cudaFree(d_piv_array));
    CUDA_CHECK(cudaFree(d_info));
    CUDA_CHECK(cudaStreamDestroy(stream));
    delete[] h_A;
    delete[] h_B;
    delete[] h_B_cpu_data;
    delete[] h_piv;
    delete[] h_A_array;
    delete[] h_B_array;
    delete[] h_piv_array;
    delete[] h_info;
    delete[] h_info_cpu;

    return 0;
}