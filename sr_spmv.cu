#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>

#ifndef CUDA_CHECK
#define CUDA_CHECK(stmt) do {                                \
  cudaError_t err__ = (stmt);                                \
  if (err__ != cudaSuccess) {                                \
    fprintf(stderr, "CUDA error %s at %s:%d -> %s\n",        \
            #stmt, __FILE__, __LINE__,                       \
            cudaGetErrorString(err__));                      \
    std::exit(EXIT_FAILURE);                                 \
  }                                                          \
} while(0)
#endif

template<typename T>
__device__ __forceinline__ T warp_reduce_sum(T v){
    unsigned mask = 0xffffffffu;
    for(int i=16; i>0; i>>=1){
        v += __shfl_down_sync(mask, v, i);
    }
    return v;
}

// Helper function for atomic addition of doubles
template<typename T>
__device__ __forceinline__ void atomic_add_double(T* address, T val) {
    if constexpr (std::is_same_v<T, double>) {
        unsigned long long* addr_as_ull = (unsigned long long*)address;
        unsigned long long old = *addr_as_ull;
        unsigned long long assumed;
        do {
            assumed = old;
            old = atomicCAS(addr_as_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
        } while (assumed != old);
    } else {
        atomicAdd(address, val);
    }
}

// kernel srcsr spmv (each warp handles one csr row and performs segmented reduction on it) 
template<typename T, typename Index=int>
__global__ void spmv_srcsr_warp_per_row(Index m, const Index* __restrict__ rowptr, const Index* __restrict__ col, const T* __restrict__ val, const T* __restrict__ x, T* y){
    const int warp_size = 32;
    const int lane = threadIdx.x %warp_size; // or threadIdx.x & 31
    const int warp_in_cta = threadIdx.x >> 5;
    const int WARPS_PER_CTA= blockDim.x >> 5;

    const Index global_warp = (Index)blockIdx.x*WARPS_PER_CTA+warp_in_cta;
    const Index row = global_warp;
    
    // Bounds checking
    if (row >= m) return;
    
    const Index start = rowptr[row];
    const Index end = rowptr[row+1];
    
    // Additional bounds checking
    if (start >= end) return;

    T sum = T(0);

    // stride the row 
    for (Index k = start+ lane; k<end; k+=warp_size){
        // Bounds checking for column index
        if (k < end && col[k] < 0) continue; // Skip invalid indices
        sum += val[k] * x[col[k]];
    }

    sum = warp_reduce_sum(sum);
    if(lane == 0) y[row] = sum;
} 

template<typename T, typename Index=int>
__global__ void spmv_srcsr_warp_per_row_long_row(Index m, const Index* __restrict__ rowptr, const Index* __restrict__ col, const T* __restrict__ val, const T* __restrict__ x, T* y, Index row_chunk){
    const int warp_size =32;
    const int lane = threadIdx.x%warp_size;
    const Index warp = (Index)blockIdx.x*(blockIdx.x>>5) + (threadIdx.x>>5);
    const Index row = blockIdx.x;
    const Index start = rowptr[row];

    if (row>=m){
        return;
    }    
    const Index end = rowptr[row+1];
    const int W = blockDim.x >> 5; // number of warps per block
    const Index chunk_id = (threadIdx.x>>5);
    const Index chunk_beg = start + chunk_id*row_chunk;
    if (chunk_beg>=end){
        return;
    }
    const Index chunk_end = min(chunk_beg + row_chunk, end);

    T sum = T(0);
    for (Index k = chunk_beg + lane; k<chunk_end; k+=warp_size){
        sum += val[k] * x[col[k]];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) atomic_add_double(&y[row], sum);
}

// Add the missing function for long rows
template<typename T, typename Index=int>
__global__ void spmv_srcsr_multiwarp_longrows(Index m, const Index* __restrict__ rowptr, const Index* __restrict__ col, const T* __restrict__ val, const T* __restrict__ x, T* y, Index row_chunk){
    const int warp_size = 32;
    const int lane = threadIdx.x % warp_size;
    const int warp_in_cta = threadIdx.x >> 5;
    const int WARPS_PER_CTA = blockDim.x >> 5;

    const Index global_warp = (Index)blockIdx.x*WARPS_PER_CTA + warp_in_cta;
    const Index row = global_warp;
    
    if (row >= m) return;
    
    const Index start = rowptr[row];
    const Index end = rowptr[row+1];
    const Index chunk_id = warp_in_cta;
    const Index chunk_beg = start + chunk_id * row_chunk;
    
    if (chunk_beg >= end) return;
    
    const Index chunk_end = min(chunk_beg + row_chunk, end);

    T sum = T(0);
    for (Index k = chunk_beg + lane; k < chunk_end; k += warp_size){
        sum += val[k] * x[col[k]];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) atomic_add_double(&y[row], sum);
}
template <typename T, typename Index=int>
void spmv_srcsr(
    Index m, Index n, Index nnz,
    const Index* d_rowptr,
    const Index* d_col,
    const T*     d_val,
    const T*     d_x,
    T*           d_y,
    bool handle_long_rows = false,
    int  warps_per_block  = 8) // 8 warps => 256 threads/CTA
{
    if(m==0) return;
        // Zero output (optional, not strictly required if writing all rows)
    CUDA_CHECK(cudaMemset(d_y, 0, sizeof(T) * m));

    if (!handle_long_rows) {
        // Simple & fast: one warp per row
        const int threads = warps_per_block * 32;
        const int blocks  = (int)((m + warps_per_block - 1) / warps_per_block);
        spmv_srcsr_warp_per_row<T,Index><<<blocks, threads>>>(
            m, d_rowptr, d_col, d_val, d_x, d_y
        );
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Long-row mode: launch one block per row with multiple warps per block.
    // Each warp processes a chunk of the row; atomically accumulates into y[row].
    // Choose chunk ~ several cache lines to keep loads coalesced.
    const int warps_per_cta = warps_per_block;    // e.g., 8 warps = 256 threads
    const int threads = warps_per_cta * 32;
    const int blocks  = (int)m;
    const Index row_chunk = 1024;  // nnz per warp-chunk (~tunable)

    spmv_srcsr_multiwarp_longrows<T,Index><<<blocks, threads>>>(
        m, d_rowptr, d_col, d_val, d_x, d_y, row_chunk
    );
    CUDA_CHECK(cudaGetLastError());
}

// CPU SpMV implementation for correctness checking
template<typename T, typename Index>
void spmv_cpu_csr(Index m, Index n, Index nnz,
                   const Index* rowptr, const Index* col, const T* val,
                   const T* x, T* y) {
    // Initialize output to zero
    std::fill(y, y + m, T(0));
    
    // Perform SpMV: y = A * x
    for (Index i = 0; i < m; i++) {
        for (Index k = rowptr[i]; k < rowptr[i + 1]; k++) {
            y[i] += val[k] * x[col[k]];
        }
    }
}

// Generate random sparse matrix
template<typename T, typename Index>
void generate_random_sparse_matrix(Index m, Index n, Index target_nnz, 
                                  std::vector<Index>& rowptr, 
                                  std::vector<Index>& col, 
                                  std::vector<T>& val,
                                  double sparsity = 0.1) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<T> val_dist(-10.0, 10.0);
    std::uniform_int_distribution<Index> col_dist(0, n-1);
    
    // Initialize rowptr
    rowptr.resize(m + 1);
    rowptr[0] = 0;
    
    // Generate random column indices and values
    col.clear();
    val.clear();
    
    // Calculate target non-zeros per row
    Index nnz_per_row = target_nnz / m;
    Index remaining_nnz = target_nnz % m;
    
    for (Index i = 0; i < m; i++) {
        Index row_nnz = nnz_per_row;
        if (i < remaining_nnz) row_nnz++;
        
        // Ensure row_nnz doesn't exceed n
        row_nnz = std::min(row_nnz, n);
        
        std::vector<bool> used_cols(n, false);
        
        for (Index j = 0; j < row_nnz; j++) {
            Index col_idx;
            int attempts = 0;
            do {
                col_idx = col_dist(gen);
                attempts++;
                if (attempts > n * 2) break; // Prevent infinite loop
            } while (used_cols[col_idx]);
            
            if (attempts <= n * 2) {
                used_cols[col_idx] = true;
                col.push_back(col_idx);
                val.push_back(val_dist(gen));
            }
        }
        
        rowptr[i + 1] = rowptr[i] + col.size() - rowptr[i];
    }
    
    // Sort columns within each row for better performance
    for (Index i = 0; i < m; i++) {
        Index start = rowptr[i];
        Index end = rowptr[i + 1];
        if (end > start) {
            std::sort(col.begin() + start, col.begin() + end);
        }
    }
    
    // Update target_nnz to actual generated nnz
    target_nnz = col.size();
}

// Verify results
template<typename T>
bool verify_results(const std::vector<T>& cpu_result, const std::vector<T>& gpu_result, 
                   T tolerance = 1e-6) {
    if (cpu_result.size() != gpu_result.size()) {
        printf("Size mismatch: CPU=%zu, GPU=%zu\n", cpu_result.size(), gpu_result.size());
        return false;
    }
    
    for (size_t i = 0; i < cpu_result.size(); i++) {
        if (std::abs(cpu_result[i] - gpu_result[i]) > tolerance) {
            printf("Mismatch at index %zu: CPU=%.6f, GPU=%.6f, diff=%.6f\n", 
                   i, cpu_result[i], gpu_result[i], std::abs(cpu_result[i] - gpu_result[i]));
            return false;
        }
    }
    return true;
}

// Benchmark function
template<typename T, typename Index>
void benchmark_spmv(Index m, Index n, Index target_nnz, int num_runs = 100) {
    printf("\n=== Benchmarking %dx%d matrix with target %d non-zeros ===\n", m, n, target_nnz);
    
    // Generate random sparse matrix
    std::vector<Index> h_rowptr, h_col;
    std::vector<T> h_val, h_x;
    
    generate_random_sparse_matrix<T, Index>(m, n, target_nnz, h_rowptr, h_col, h_val);
    
    Index actual_nnz = h_val.size();
    printf("Actual non-zeros generated: %d\n", actual_nnz);
    
    if (actual_nnz == 0) {
        printf("Error: No non-zeros generated. Skipping benchmark.\n");
        return;
    }
    
    // Generate random input vector
    h_x.resize(n);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<T> dist(-5.0, 5.0);
    for (Index i = 0; i < n; i++) {
        h_x[i] = dist(gen);
    }
    
    // CPU computation
    std::vector<T> h_y_cpu(m);
    auto cpu_start = std::chrono::high_resolution_clock::now();
    for (int run = 0; run < num_runs; run++) {
        spmv_cpu_csr<T, Index>(m, n, actual_nnz, h_rowptr.data(), h_col.data(), 
                               h_val.data(), h_x.data(), h_y_cpu.data());
    }
    auto cpu_end = std::chrono::high_resolution_clock::now();
    auto cpu_time = std::chrono::duration_cast<std::chrono::microseconds>(cpu_end - cpu_start);
    
    // GPU computation
    Index *d_rowptr = nullptr, *d_col = nullptr;
    T *d_val = nullptr, *d_x = nullptr, *d_y = nullptr;
    
    CUDA_CHECK(cudaMalloc(&d_rowptr, sizeof(Index) * (m + 1)));
    CUDA_CHECK(cudaMalloc(&d_col, sizeof(Index) * actual_nnz));
    CUDA_CHECK(cudaMalloc(&d_val, sizeof(T) * actual_nnz));
    CUDA_CHECK(cudaMalloc(&d_x, sizeof(T) * n));
    CUDA_CHECK(cudaMalloc(&d_y, sizeof(T) * m));
    
    CUDA_CHECK(cudaMemcpy(d_rowptr, h_rowptr.data(), sizeof(Index) * (m + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col, h_col.data(), sizeof(Index) * actual_nnz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), sizeof(T) * actual_nnz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), sizeof(T) * n, cudaMemcpyHostToDevice));
    
    // Warm up
    spmv_srcsr<T, Index>(m, n, actual_nnz, d_rowptr, d_col, d_val, d_x, d_y, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Benchmark
    auto gpu_start = std::chrono::high_resolution_clock::now();
    for (int run = 0; run < num_runs; run++) {
        spmv_srcsr<T, Index>(m, n, actual_nnz, d_rowptr, d_col, d_val, d_x, d_y, false);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto gpu_end = std::chrono::high_resolution_clock::now();
    auto gpu_time = std::chrono::duration_cast<std::chrono::microseconds>(gpu_end - gpu_start);
    
    // Get GPU results
    std::vector<T> h_y_gpu(m);
    CUDA_CHECK(cudaMemcpy(h_y_gpu.data(), d_y, sizeof(T) * m, cudaMemcpyDeviceToHost));
    
    // Verify correctness
    bool correct = verify_results(h_y_cpu, h_y_gpu);
    printf("Correctness: %s\n", correct ? "PASS" : "FAIL");
    
    // Performance metrics
    double cpu_avg = cpu_time.count() / (double)num_runs;
    double gpu_avg = gpu_time.count() / (double)num_runs;
    double speedup = cpu_avg / gpu_avg;
    
    printf("CPU avg time: %.3f μs\n", cpu_avg);
    printf("GPU avg time: %.3f μs\n", gpu_avg);
    printf("Speedup: %.2fx\n", speedup);
    
    // Cleanup
    cudaFree(d_rowptr);
    cudaFree(d_col);
    cudaFree(d_val);
    cudaFree(d_x);
    cudaFree(d_y);
}

int main(){
    using T = double; using I = int;

    // Test case 1: Small matrix (original)
    printf("=== Test Case 1: Small Matrix ===\n");
    // A =
    // [10 0 0 0 2]
    // [ 3 0 0 0 0]
    // [ 0 0 5 0 0]
    // [ 0 7 0 8 0]
    std::vector<I> h_rowptr = {0,2,3,4,6};
    std::vector<I> h_col    = {0,4, 0, 2,1,3};
    std::vector<T> h_val    = {10,2, 3, 5,7,8};
    std::vector<T> h_x      = {1,2,3,4,5};
    int m = 4, n = 5, nnz = (int)h_col.size();

    I *d_rowptr=nullptr, *d_col=nullptr;
    T *d_val=nullptr, *d_x=nullptr, *d_y=nullptr;

    CUDA_CHECK(cudaMalloc(&d_rowptr, sizeof(I)*(m+1)));
    CUDA_CHECK(cudaMalloc(&d_col,    sizeof(I)*nnz));
    CUDA_CHECK(cudaMalloc(&d_val,    sizeof(T)*nnz));
    CUDA_CHECK(cudaMalloc(&d_x,      sizeof(T)*n));
    CUDA_CHECK(cudaMalloc(&d_y,      sizeof(T)*m));

    CUDA_CHECK(cudaMemcpy(d_rowptr, h_rowptr.data(), sizeof(I)*(m+1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col,    h_col.data(),    sizeof(I)*nnz,   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val,    h_val.data(),    sizeof(T)*nnz,   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x,      h_x.data(),      sizeof(T)*n,     cudaMemcpyHostToDevice));

    // Run SR-CSR (warp-per-row)
    spmv_srcsr<T,I>(m, n, nnz, d_rowptr, d_col, d_val, d_x, d_y, /*handle_long_rows=*/false);

    std::vector<T> h_y(m);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, sizeof(T)*m, cudaMemcpyDeviceToHost));

    printf("GPU Results:\n");
    for (int i=0;i<m;++i) printf("y[%d]=%.1f\n", i, h_y[i]); // expect [20,3,15,46]

    // CPU verification
    std::vector<T> h_y_cpu(m);
    spmv_cpu_csr<T,I>(m, n, nnz, h_rowptr.data(), h_col.data(), h_val.data(), h_x.data(), h_y_cpu.data());
    
    printf("CPU Results:\n");
    for (int i=0;i<m;++i) printf("y[%d]=%.1f\n", i, h_y_cpu[i]);
    
    bool correct = verify_results(h_y_cpu, h_y);
    printf("Correctness: %s\n", correct ? "PASS" : "FAIL");

    cudaFree(d_rowptr); cudaFree(d_col); cudaFree(d_val); cudaFree(d_x); cudaFree(d_y);

    // Test case 2: Medium matrix
    benchmark_spmv<T,I>(1000, 1000, 10000, 50);
    
    // Test case 3: Large matrix
    benchmark_spmv<T,I>(10000, 10000, 100000, 20);
    
    // Test case 4: Very large matrix
    benchmark_spmv<T,I>(50000, 50000, 500000, 10);

    return 0;
}
