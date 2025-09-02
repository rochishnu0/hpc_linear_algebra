#include <cuda_runtime.h>
#include <iostream>
#include <cmath> // For std::abs

__global__ void scalar_csr_kernel(const int m,
                                  const int *__restrict__ row_offsets,
                                  const int *__restrict__ cols,
                                  const double *__restrict__ vals,
                                  const double *__restrict__ x,
                                  double *__restrict__ y,
                                  const double alpha,
                                  const double beta)
{
  const int row = threadIdx.x + blockDim.x * blockIdx.x;
  if (row < m) {
    // determine the start and ends of each row
    int p = row_offsets[row];
    int q = row_offsets[row+1];

    // execute the full sparse row * vector dot product operation
    double sum = 0;
    for (int i = p; i < q; i++) {
      sum += vals[i] * x[cols[i]];
    }

    // write to memory
    if (beta == 0) {
      y[row] = alpha * sum;
    } else {
      y[row] = alpha * sum + beta * y[row];
    }
  }
}

void scalar_csr(int m,
                int threads_per_block,
                int * row_offsets,
                int * cols,
                double * vals,
                double * x,
                double * y,
                double alpha,
                double beta)
{
  int num_blocks = (m + threads_per_block - 1) / threads_per_block;
  dim3 grid(num_blocks, 1, 1);
  dim3 block(threads_per_block, 1, 1);
  scalar_csr_kernel<<<grid, block>>>(m, row_offsets, cols, vals, x, y, alpha, beta);
}


template <int THREADS_PER_ROW >
__global__ void vector_csr_kernel(const int m,
                                  const int *__restrict__ row_offsets,
                                  const int *__restrict__ cols,
                                  const double *__restrict__ vals,
                                  const double *__restrict__ x,
                                  double *__restrict__ y,
                                  const double alpha,
                                  const double beta)
{
    const int row = blockDim.y * blockIdx.x + threadIdx.y;

    if (row < m) {
        int p = row_offsets[row];
        int q = row_offsets[row+1];

        double sum = 0;
        for (int i = p + threadIdx.x; i < q; i += THREADS_PER_ROW) {
            sum += vals[i] * x[cols[i]];
        }
        
        // Warp-level reduction using shuffle
        #pragma unroll 
        for (int i = THREADS_PER_ROW >> 1; i > 0; i >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, i);
        }
        
        if (threadIdx.x == 0) {
            if (beta == 0) {
                y[row] = alpha * sum;
            } else {
                y[row] = alpha * sum + beta * y[row];
            }
        }
    }
}

// write a function prevPowerOf2(int n) that returns the largest power of 2 less than or equal to n
int prevPowerOf2(int n){
    if (n <= 0) return 1;
    int power = 1;
    while (power <= n){
        power *= 2;
    }
    return power/2;
}
void vector_csr(int m,
int threads_per_block,
int warpSize,
int *row_offsets,
int *cols,
double *vals,
double *x,
double *y,
double alpha,
double beta,
int nnz){
    int nnz_per_row_avg = nnz/m;
    int threads_per_row = prevPowerOf2(nnz_per_row_avg);
    threads_per_row = (threads_per_row > warpSize) ? warpSize : threads_per_row;
    threads_per_row = (threads_per_row < 1) ? 1 : threads_per_row;
    
    int rows_per_block = threads_per_block/threads_per_row;
    rows_per_block = (rows_per_block < 1) ? 1 : rows_per_block;
    int num_blocks = (m + rows_per_block - 1)/rows_per_block;

    dim3 grid(num_blocks, 1, 1);
    dim3 block(threads_per_row, rows_per_block, 1);

    if (threads_per_row <= 2)
        vector_csr_kernel<2><<<grid, block>>>(m, row_offsets, cols, vals, x, y, alpha, beta);
    else if (threads_per_row <= 4)
        vector_csr_kernel<4><<<grid, block>>>(m, row_offsets, cols, vals, x, y, alpha, beta);
    else if (threads_per_row <= 8)
        vector_csr_kernel<8><<<grid, block>>>(m, row_offsets, cols, vals, x, y, alpha, beta);
    else if (threads_per_row <= 16)
        vector_csr_kernel<16><<<grid, block>>>(m, row_offsets, cols, vals, x, y, alpha, beta);
    else if (threads_per_row <= 32)
        vector_csr_kernel<32><<<grid, block>>>(m, row_offsets, cols, vals, x, y, alpha, beta);
}
int main() {
    // Test parameters for larger matrix
    const int m = 10000;  // number of rows
    const int n = 10000;  // number of columns
    const int nnz = 50000; // number of non-zeros (sparse matrix)
    
    std::cout << "Testing with large sparse matrix:" << std::endl;
    std::cout << "Matrix size: " << m << "x" << n << std::endl;
    std::cout << "Non-zeros: " << nnz << std::endl;
    std::cout << "Sparsity: " << (100.0 * nnz) / (m * n) << "%" << std::endl;
    
    // Ensure we have enough non-zeros for diagonal elements
    if (nnz < m) {
        std::cerr << "Error: nnz must be at least " << m << " for diagonal elements" << std::endl;
        return -1;
    }
    
    // Allocate host memory
    int *h_row_offsets = new int[m + 1];
    int *h_cols = new int[nnz];
    double *h_vals = new double[nnz];
    double *h_x = new double[n];
    double *h_y_scalar = new double[m];
    double *h_y_vector = new double[m];
    
    // Generate a random sparse matrix with diagonal dominance
    srand(42); // Fixed seed for reproducibility
    
    // Initialize row offsets
    h_row_offsets[0] = 0;
    int current_nnz = 0;
    
    for (int i = 0; i < m; i++) {
        // Each row has 3-7 non-zeros on average, but ensure we don't exceed nnz
        int max_possible_nnz = nnz - current_nnz;
        int row_nnz = std::min(3 + (rand() % 5), max_possible_nnz);
        row_nnz = std::min(row_nnz, n); // Don't exceed column count
        
        if (row_nnz <= 0) break; // Stop if we can't add more non-zeros
        
        // Ensure diagonal element is always present for stability
        h_cols[current_nnz] = i;
        h_vals[current_nnz] = 10.0 + (rand() % 90); // Strong diagonal
        current_nnz++;
        
        // Add random off-diagonal elements
        for (int j = 1; j < row_nnz && current_nnz < nnz; j++) {
            int col = rand() % n;
            // Avoid duplicate columns
            bool duplicate = false;
            for (int k = current_nnz - row_nnz; k < current_nnz; k++) {
                if (h_cols[k] == col) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) {
                h_cols[current_nnz] = col;
                h_vals[current_nnz] = -1.0 + (rand() % 200) / 100.0; // Small off-diagonal
                current_nnz++;
            }
        }
        h_row_offsets[i + 1] = current_nnz;
    }
    
    std::cout << "Generated " << current_nnz << " non-zeros out of " << nnz << " allocated" << std::endl;
    
    // Generate random input vector
    for (int i = 0; i < n; i++) {
        h_x[i] = -5.0 + (rand() % 1000) / 100.0;
    }
    
    // Initialize output vectors
    for (int i = 0; i < m; i++) {
        h_y_scalar[i] = 0.0;
        h_y_vector[i] = 0.0;
    }
    
    // Allocate device memory
    int *d_row_offsets, *d_cols;
    double *d_vals, *d_x, *d_y_scalar, *d_y_vector;
    
    cudaMalloc(&d_row_offsets, (m + 1) * sizeof(int));
    cudaMalloc(&d_cols, nnz * sizeof(int));
    cudaMalloc(&d_vals, nnz * sizeof(double));
    cudaMalloc(&d_x, n * sizeof(double));
    cudaMalloc(&d_y_scalar, m * sizeof(double));
    cudaMalloc(&d_y_vector, m * sizeof(double));
    
    // Copy data to device
    cudaMemcpy(d_row_offsets, h_row_offsets, (m + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cols, h_cols, nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vals, h_vals, nnz * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, n * sizeof(double), cudaMemcpyHostToDevice);
    
    // Initialize output vectors to zero
    cudaMemset(d_y_scalar, 0, m * sizeof(double));
    cudaMemset(d_y_vector, 0, m * sizeof(double));
    
    // Test parameters
    const int threads_per_block = 256;
    const int warpSize = 32;
    const double alpha = 1.0;
    const double beta = 0.0;
    
    // Create CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float time_scalar, time_vector;
    
    // Test scalar CSR kernel with timing
    std::cout << "Testing scalar CSR kernel..." << std::endl;
    cudaEventRecord(start);
    scalar_csr(m, threads_per_block, d_row_offsets, d_cols, d_vals, d_x, d_y_scalar, alpha, beta);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time_scalar, start, stop);
    
    // Test vector CSR kernel with timing
    std::cout << "Testing vector CSR kernel..." << std::endl;
    cudaEventRecord(start);
    vector_csr(m, threads_per_block, warpSize, d_row_offsets, d_cols, d_vals, d_x, d_y_vector, alpha, beta, nnz);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time_vector, start, stop);
    
    // Copy results back to host
    cudaMemcpy(h_y_scalar, d_y_scalar, m * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_y_vector, d_y_vector, m * sizeof(double), cudaMemcpyDeviceToHost);
    
    // Check for CUDA errors
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(error) << std::endl;
        return -1;
    }
    
    // Print timing results
    std::cout << "\nPerformance Results:" << std::endl;
    std::cout << "Scalar CSR time: " << time_scalar << " ms" << std::endl;
    std::cout << "Vector CSR time: " << time_vector << " ms" << std::endl;
    std::cout << "Speedup: " << time_scalar / time_vector << "x" << std::endl;
    
    // Validate that both kernels produce the same result
    bool kernels_match = true;
    const double tolerance = 1e-6;
    double max_diff = 0.0;
    
    for (int i = 0; i < m; i++) {
        double diff = std::abs(h_y_scalar[i] - h_y_vector[i]);
        if (diff > tolerance) {
            kernels_match = false;
        }
        if (diff > max_diff) {
            max_diff = diff;
        }
    }
    
    std::cout << "\nValidation:" << std::endl;
    std::cout << "Kernels match: " << (kernels_match ? "PASS" : "FAIL") << std::endl;
    std::cout << "Max difference: " << max_diff << std::endl;
    
    // Print first few results for verification
    std::cout << "\nFirst 5 results comparison:" << std::endl;
    std::cout << "Scalar CSR: ";
    for (int i = 0; i < std::min(5, m); i++) {
        std::cout << h_y_scalar[i] << " ";
    }
    std::cout << std::endl;
    
    std::cout << "Vector CSR: ";
    for (int i = 0; i < std::min(5, m); i++) {
        std::cout << h_y_vector[i] << " ";
    }
    std::cout << std::endl;
    
    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_row_offsets);
    cudaFree(d_cols);
    cudaFree(d_vals);
    cudaFree(d_x);
    cudaFree(d_y_scalar);
    cudaFree(d_y_vector);
    
    // Cleanup host memory
    delete[] h_row_offsets;
    delete[] h_cols;
    delete[] h_vals;
    delete[] h_x;
    delete[] h_y_scalar;
    delete[] h_y_vector;
    
    return 0;
}
