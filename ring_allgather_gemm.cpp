// ring_allgather_gemm.cpp
// Build: mpicxx ring_allgather_gemm.cpp -O3 -lblas -fopenmp -o ring_allgather_gemm
// Run:   mpirun -np P ./ring_allgather_gemm M K N
//
// Matrix distribution:
// - A: row-partitioned across processors (each processor gets some rows of A)
// - B: column-partitioned across processors (each processor gets some columns of B)  
// - C: row-partitioned like A (each processor computes some rows of C)
// Local multiply uses cblas_dgemm (row-major).

#include <mpi.h>
#include <cblas.h>
#include <vector>
#include <random>
#include <cassert>
#include <cstring>
#include <iostream>
#include <algorithm>
#include <iomanip> // Required for std::fixed and std::setprecision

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

    // Allocate local blocks (row-major)
    std::vector<double> A(m_local * K);
    std::vector<double> C(m_local * N, 0.0);

    // Local B panel for this rank; also temp buffers for ring
    const int n_my = n_local[rank];
    std::vector<double> B_my(K * n_my);
    const int n_max = *std::max_element(n_local.begin(), n_local.end());
    std::vector<double> B_send(K * n_max), B_recv(K * n_max);

    // Create full matrices on rank 0 and distribute
    std::vector<double> A_full, B_full;
    if (rank == 0) {
        A_full.resize(M * K);
        B_full.resize(K * N);
        
        // Fill full matrices with reproducible pseudo-random numbers
        std::mt19937_64 rng(1234);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        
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
    MPI_Bcast(A_full.data(), M * K, MPI_DOUBLE, 0, comm);
    MPI_Bcast(B_full.data(), K * N, MPI_DOUBLE, 0, comm);
    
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

    // Debug: print local sizes and sample values
    std::cout << "Rank " << rank << ": m_local=" << m_local << ", n_my=" << n_my 
              << ", A size=" << A.size() << ", B_my size=" << B_my.size() << "\n";
    if (m_local > 0 && n_my > 0) {
        std::cout << "Rank " << rank << ": A[0,0]=" << A[0] << ", B_my[0,0]=" << B_my[0] << "\n";
        if (n_my > 1) {
            std::cout << "Rank " << rank << ": B_my[0,1]=" << B_my[n_my] << "\n";
        }
        if (K > 1) {
            std::cout << "Rank " << rank << ": B_my[1,0]=" << B_my[1] << "\n";
        }
    }

    // Initialize send buffer with my local B panel
    if (n_my > 0) {
        std::memcpy(B_send.data(), B_my.data(), sizeof(double) * K * n_my);
    }

    // Helper to do C(:, j0 : j0+jn-1) += A * Bpanel  (A: m_local×K, Bpanel: K×jn)
    auto axpy_gemm_into_Cslice = [&](const double* Bpanel, int j0, int jn) {
        if (jn == 0) return;
        // CBLAS row-major: C(m×jn) = A(m×K) * B(K×jn) + C
        // We stride inside C to the starting column j0.
        // Make a temporary view pointer into C at column j0 (row-major).
        double* Cslice = C.data() + j0;  // offset to first column across rows
        // Because we are in row-major contiguous rows, leading dimension for C is N.
        // For BLAS call, we pass lda = K for A, ldb = jn for B (row-major B?).
        // BUT: cblas_dgemm with CblasRowMajor expects: A(m×K), B(K×n), C(m×n), lda=K, ldb=n, ldc=N.
        // Here Bpanel is stored column-consecutive per row-major K×jn, so ldb=jn is correct.
        // Cslice is not a compact m×jn block (its row stride = N). That's fine: we set ldc = N.
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    m_local, jn, K,
                    1.0,
                    A.data(), K,
                    Bpanel, jn,
                    1.0,
                    Cslice, N);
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
            axpy_gemm_into_Cslice(B_send.data(), j0, jn);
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
            MPI_Irecv(B_recv.data(), recv_count, MPI_DOUBLE, prev, 777, comm, &reqs[0]);
            MPI_Isend(B_send.data(), send_count, MPI_DOUBLE, next, 777, comm, &reqs[1]);
            MPI_Waitall(2, reqs, stats);

            // Advance: received new panel -> becomes B_send for the next loop
            std::swap(B_send, B_recv);
            curr_owner = next_owner;
        }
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
        std::vector<double> C_ref(M * N, 0.0);
        
        // Print some sample values for verification
        std::cout << "Sample A[0,0] = " << A_full[0] << ", A[0,K-1] = " << A_full[K-1] << "\n";
        std::cout << "Sample B[0,0] = " << B_full[0] << ", B[K-1,N-1] = " << B_full[K*N-1] << "\n";
        
        // Compute reference result: C = A * B using the same full matrices
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    M, N, K,
                    1.0,
                    A_full.data(), K,
                    B_full.data(), N,
                    0.0,
                    C_ref.data(), N);
        
        // Calculate reference checksum
        double ref_checksum = 0.0;
        for (double x : C_ref) ref_checksum += x;
        std::cout << "Reference Checksum(C) = " << std::fixed << std::setprecision(6) << ref_checksum << "\n";
    }

    // Optional: simple correctness check by reducing a checksum of local C
    double local_sum = 0.0;
    for (double x : C) local_sum += x;
    double global_sum = 0.0;
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
    if (rank == 0) {
        std::cout << "MPI Distributed Checksum(C) = " << std::fixed << std::setprecision(6) << global_sum << "\n";
    }

    MPI_Finalize();
    return 0;
}
