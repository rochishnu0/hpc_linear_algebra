// cublaslt_ring_allgather_gemm.cu
// Build: mpicxx -x cuda cublaslt_ring_allgather_gemm.cu -lcudart -lcublasLt -lcublas -o cublaslt_ring_allgather_gemm
// Run:   mpirun -np P ./cublaslt_ring_allgather_gemm M K N
//
// Matrix distribution:
// - A: row-partitioned across processors (each processor gets some rows of A)
// - B: column-partitioned across processors (each processor gets some columns of B)  
// - C: row-partitioned like A (each processor computes some rows of C)
// Local multiply uses cuBLASLt (row-major).
// Single GPU shared among all MPI processes with coordinated access.

#include <mpi.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <vector>
#include <random>
#include <cassert>
#include <cstring>
#include <iostream>
#include <algorithm>
#include <iomanip>
#include <mutex>

// CUDA error checking macros
#define CHECK_CUDA(call) do { \
  cudaError_t err = (call); \
  if (err != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
    std::exit(EXIT_FAILURE); \
  } \
} while(0)

#define CHECK_CUBLAS(call) do { \
  cublasStatus_t s = (call); \
  if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS/cuBLASLt error %d at %s:%d\n", int(s), __FILE__, __LINE__); \
    std::exit(EXIT_FAILURE); \
  } \
} while(0)

// Global GPU mutex for coordinated access
std::mutex gpu_mutex;
static cublasLtHandle_t g_lt_handle = nullptr;
static bool g_lt_initialized = false;

// Cleanup cuBLASLt handle
static void cleanup_cublaslt() {
    std::lock_guard<std::mutex> lock(gpu_mutex);
    if (g_lt_initialized && g_lt_handle) {
        cublasLtDestroy(g_lt_handle);
        g_lt_handle = nullptr;
        g_lt_initialized = false;
    }
}

static inline int owner_count(int global, int p, int r) {
    // block distribution: first (global % p) ranks get +1
    int base = global / p;
    int extra = (r < (global % p)) ? 1 : 0;
    return base + extra;
}

static inline int owner_disp(int global, int p, int r) {
    // displacement of rank r in 0..global-1 with same rule
    int rem = global % p;
    int base = (global / p);
    // sum counts of ranks [0..r-1]
    if (r <= 0) return 0;
    int sum = r * base + std::min(r, rem);
    return sum;
}

// GPU matrix multiplication using cuBLASLt
static void gpu_gemm_row_major(int M, int N, int K,
                               const float* dA, const float* dB, float* dC,
                               cudaStream_t stream = 0) {
    cublasLtHandle_t lt;
    {
        std::lock_guard<std::mutex> lock(gpu_mutex);
        if (!g_lt_initialized) {
            CHECK_CUBLAS(cublasLtCreate(&g_lt_handle));
            g_lt_initialized = true;
        }
        lt = g_lt_handle;
    }
    
    // Create descriptors
    cublasLtMatmulDesc_t opDesc;
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    
    cublasOperation_t trans = CUBLAS_OP_N;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
        opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
        opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &trans, sizeof(trans)));
    
    // Matrix layouts (row-major)
    const int lda = K;
    const int ldb = N;
    const int ldc = N;
    
    cublasLtMatrixLayout_t Adesc, Bdesc, Cdesc;
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_32F, M, K, lda));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_32F, K, N, ldb));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_32F, M, N, ldc));
    
    // Set row-major order
    cublasLtOrder_t rowOrder = CUBLASLT_ORDER_ROW;
    CHECK_CUBLAS(cublasLtMatrixLayoutSetAttribute(
        Adesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &rowOrder, sizeof(rowOrder)));
    CHECK_CUBLAS(cublasLtMatrixLayoutSetAttribute(
        Bdesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &rowOrder, sizeof(rowOrder)));
    CHECK_CUBLAS(cublasLtMatrixLayoutSetAttribute(
        Cdesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &rowOrder, sizeof(rowOrder)));
    
    // Find best algorithm
    cublasLtMatmulHeuristicResult_t heuristicResult;
    cublasLtMatmulPreference_t preference;
    CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&preference));
    
    size_t workspaceSize = 0;
    CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(
        preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspaceSize, sizeof(workspaceSize)));
    
    int returnedResults = 0;
    CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(
        lt, opDesc, Adesc, Bdesc, Cdesc, Cdesc, preference, 1, &heuristicResult, &returnedResults));
    
    if (returnedResults == 0) {
        fprintf(stderr, "No algorithm found!\n");
        std::exit(EXIT_FAILURE);
    }
    
    // Perform matrix multiplication
    const float alpha = 1.0f, beta = 1.0f; // beta=1.0 for accumulation
    void* workspace = nullptr;
    size_t matmulWorkspaceSize = 0;
    
    CHECK_CUBLAS(cublasLtMatmul(lt, opDesc, &alpha, dA, Adesc, dB, Bdesc, &beta, dC, Cdesc, dC, Cdesc, 
                                &heuristicResult.algo, workspace, matmulWorkspaceSize, stream));
    
    // Cleanup descriptors
    CHECK_CUBLAS(cublasLtMatmulPreferenceDestroy(preference));
    CHECK_CUBLAS(cublasLtMatmulDescDestroy(opDesc));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(Adesc));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(Bdesc));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(Cdesc));
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm comm = MPI_COMM_WORLD;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (argc < 4) {
        if (rank == 0) {
            std::cerr << "Usage: " << argv[0] << " M K N\n";
        }
        MPI_Abort(comm, 1);
    }
    
    const int M = std::atoi(argv[1]);
    const int K = std::atoi(argv[2]);
    const int N = std::atoi(argv[3]);

    // Per-rank local sizes for A rows and B columns
    const int m_local = owner_count(M, size, rank);
    const int m_disp  = owner_disp(M, size, rank);

    // For B: variable panel sizes and displacements for all ranks
    std::vector<int> n_local(size), n_disp(size);
    for (int r = 0; r < size; ++r) {
        n_local[r] = owner_count(N, size, r);
        n_disp[r]  = owner_disp(N, size, r);
    }

    // Allocate local blocks (row-major) - using float for GPU compatibility
    std::vector<float> A(m_local * K);
    std::vector<float> C(m_local * N, 0.0f);

    // Local B panel for this rank; also temp buffers for ring
    const int n_my = n_local[rank];
    std::vector<float> B_my(K * n_my);
    const int n_max = *std::max_element(n_local.begin(), n_local.end());
    std::vector<float> B_send(K * n_max), B_recv(K * n_max);

    // Create full matrices on rank 0 and distribute
    std::vector<float> A_full, B_full;
    if (rank == 0) {
        A_full.resize(M * K);
        B_full.resize(K * N);
        
        // Fill full matrices with reproducible pseudo-random numbers
        std::mt19937_64 rng(1234);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < K; ++j) {
                A_full[i * K + j] = dist(rng);
            }
        }
        
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < N; ++j) {
                B_full[i * N + j] = dist(rng);
            }
        }
    }
    
    // Broadcast full matrices to all ranks
    A_full.resize(M * K);
    B_full.resize(K * N);
    MPI_Bcast(A_full.data(), M * K, MPI_FLOAT, 0, comm);
    MPI_Bcast(B_full.data(), K * N, MPI_FLOAT, 0, comm);
    
    // Extract local portions: A gets rows, B gets columns
    for (int i = 0; i < m_local; ++i) {
        for (int j = 0; j < K; ++j) {
            int global_i = m_disp + i;
            A[i * K + j] = A_full[global_i * K + j];
        }
    }
    
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < n_my; ++j) {
            int global_j = n_disp[rank] + j;
            B_my[i * n_my + j] = B_full[i * N + global_j];
        }
    }

    // Initialize send buffer with my local B panel
    if (n_my > 0) {
        std::memcpy(B_send.data(), B_my.data(), sizeof(float) * K * n_my);
    }

    // GPU memory allocation (coordinated access)
    float *dA = nullptr, *dC = nullptr;
    float *dB_send = nullptr, *dB_recv = nullptr;
    
    {
        std::lock_guard<std::mutex> lock(gpu_mutex);
        if (m_local > 0) {
            CHECK_CUDA(cudaMalloc(&dA, sizeof(float) * m_local * K));
            CHECK_CUDA(cudaMalloc(&dC, sizeof(float) * m_local * N));
            CHECK_CUDA(cudaMemcpy(dA, A.data(), sizeof(float) * m_local * K, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemset(dC, 0, sizeof(float) * m_local * N));
        }
        
        if (n_max > 0) {
            CHECK_CUDA(cudaMalloc(&dB_send, sizeof(float) * K * n_max));
            CHECK_CUDA(cudaMalloc(&dB_recv, sizeof(float) * K * n_max));
        }
    }

    // Helper to do C(:, j0 : j0+jn-1) += A * Bpanel using GPU
    auto gpu_axpy_gemm_into_Cslice = [&](const float* Bpanel, int j0, int jn) {
        if (jn == 0) return;
        
        // Copy B panel to GPU (hold mutex only for memory operations)
        {
            std::lock_guard<std::mutex> lock(gpu_mutex);
            CHECK_CUDA(cudaMemcpy(dB_send, Bpanel, sizeof(float) * K * jn, cudaMemcpyHostToDevice));
        }
        
        // Create a view into C starting at column j0
        float* dCslice = dC + j0;
        
        // Perform GPU GEMM: Cslice += A * Bpanel (without holding mutex)
        gpu_gemm_row_major(m_local, jn, K, dA, dB_send, dCslice);
    };

    // Ring allgather + GEMM
    int curr_owner = rank; // the B panel currently in B_send belongs to this owner
    MPI_Request reqs[2];
    MPI_Status stats[2];

    for (int step = 0; step < size; ++step) {
        // 1) Compute with current panel
        const int j0 = n_disp[curr_owner];
        const int jn = n_local[curr_owner];
        if (jn > 0) {
            gpu_axpy_gemm_into_Cslice(B_send.data(), j0, jn);
        }

        // 2) Post nonblocking send/recv to rotate B panels unless this is the last step
        if (step < size - 1) {
            const int next = (rank + 1) % size;
            const int prev = (rank - 1 + size) % size;

            // The next panel we will hold comes from 'prev' and belongs to owner:
            int next_owner = (curr_owner - 1 + size) % size;
            const int send_count = K * n_local[curr_owner];     // send current panel size
            const int recv_count = K * n_local[next_owner];     // expect size of incoming owner panel

            // Safe to send/recv zero-count if some panel is empty
            MPI_Irecv(B_recv.data(), recv_count, MPI_FLOAT, prev, 777, comm, &reqs[0]);
            MPI_Isend(B_send.data(), send_count, MPI_FLOAT, next, 777, comm, &reqs[1]);
            
            // Wait for both operations to complete before proceeding
            MPI_Waitall(2, reqs, stats);

            // Advance: received new panel -> becomes B_send for the next loop
            std::swap(B_send, B_recv);
            curr_owner = next_owner;
        }
    }

    // Copy result back from GPU
    if (m_local > 0) {
        std::lock_guard<std::mutex> lock(gpu_mutex);
        CHECK_CUDA(cudaMemcpy(C.data(), dC, sizeof(float) * m_local * N, cudaMemcpyDeviceToHost));
    }

    // Correctness check: compare with single processor GEMM
    if (rank == 0) {
        std::cout << "Computing reference result with single processor GEMM...\n";
        std::cout << "Matrix dimensions: A(" << M << "×" << K << "), B(" << K << "×" << N << "), C(" << M << "×" << N << ")\n";
        std::cout << "MPI size: " << size << "\n";
        
        // Print local sizes for debugging
        for (int r = 0; r < size; ++r) {
            std::cout << "Rank " << r << ": m_local=" << owner_count(M, size, r) 
                      << ", n_local=" << owner_count(N, size, r) << "\n";
        }
        
        // Use the same full matrices that were already created
        std::vector<float> C_ref(M * N, 0.0f);
        
        // Print some sample values for verification
        std::cout << "Sample A[0,0] = " << A_full[0] << ", A[0,K-1] = " << A_full[K-1] << "\n";
        std::cout << "Sample B[0,0] = " << B_full[0] << ", B[K-1,N-1] = " << B_full[K*N-1] << "\n";
        
        // Compute reference result on GPU using cuBLASLt
        float *dA_full = nullptr, *dB_full = nullptr, *dC_ref = nullptr;
        
        {
            std::lock_guard<std::mutex> lock(gpu_mutex);
            CHECK_CUDA(cudaMalloc(&dA_full, sizeof(float) * M * K));
            CHECK_CUDA(cudaMalloc(&dB_full, sizeof(float) * K * N));
            CHECK_CUDA(cudaMalloc(&dC_ref, sizeof(float) * M * N));
            
            CHECK_CUDA(cudaMemcpy(dA_full, A_full.data(), sizeof(float) * M * K, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dB_full, B_full.data(), sizeof(float) * K * N, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemset(dC_ref, 0, sizeof(float) * M * N));
        }
        
        // Perform reference GEMM on GPU
        gpu_gemm_row_major(M, N, K, dA_full, dB_full, dC_ref);
        
        // Copy result back
        {
            std::lock_guard<std::mutex> lock(gpu_mutex);
            CHECK_CUDA(cudaMemcpy(C_ref.data(), dC_ref, sizeof(float) * M * N, cudaMemcpyDeviceToHost));
        }
        
        // Calculate reference checksum
        float ref_checksum = 0.0f;
        for (float x : C_ref) ref_checksum += x;
        std::cout << "Reference Checksum(C) = " << std::fixed << std::setprecision(6) << ref_checksum << "\n";
        
        // Cleanup GPU memory
        {
            std::lock_guard<std::mutex> lock(gpu_mutex);
            CHECK_CUDA(cudaFree(dA_full));
            CHECK_CUDA(cudaFree(dB_full));
            CHECK_CUDA(cudaFree(dC_ref));
        }
        
        std::cout << "Reference computation completed.\n";
    }
    
    // Ensure all ranks wait for rank 0 to complete reference computation
    MPI_Barrier(comm);
    if (rank == 0) {
        std::cout << "All ranks synchronized after reference computation.\n";
    }

    // Optional: simple correctness check by reducing a checksum of local C
    float local_sum = 0.0f;
    for (float x : C) local_sum += x;
    float global_sum = 0.0f;
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_FLOAT, MPI_SUM, 0, comm);
    if (rank == 0) {
        std::cout << "MPI Distributed Checksum(C) = " << std::fixed << std::setprecision(6) << global_sum << "\n";
    }

    // Cleanup GPU memory
    {
        std::lock_guard<std::mutex> lock(gpu_mutex);
        if (dA) CHECK_CUDA(cudaFree(dA));
        if (dC) CHECK_CUDA(cudaFree(dC));
        if (dB_send) CHECK_CUDA(cudaFree(dB_send));
        if (dB_recv) CHECK_CUDA(cudaFree(dB_recv));
    }

    // Cleanup cuBLASLt (only on rank 0 to avoid multiple destructions)
    if (rank == 0) {
        cleanup_cublaslt();
    }

    MPI_Finalize();
    return 0;
} 