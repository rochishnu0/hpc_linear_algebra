# Ring Allgather GEMM Implementation

This repository contains implementations of a distributed matrix multiplication algorithm using the ring allgather pattern with both CPU (C++) and GPU (CUDA) versions.

## Algorithm Overview

The algorithm implements distributed matrix multiplication C = A × B where:
- **Matrix A**: Row-partitioned across MPI processes (each process gets some rows of A)
- **Matrix B**: Column-partitioned across MPI processes (each process gets some columns of B)
- **Matrix C**: Row-partitioned like A (each process computes some rows of C)

The computation uses a ring allgather pattern where B panels are circulated around the ring of processes, and each process performs local GEMM operations with its portion of A and the current B panel.

## Files

- `ring_allgather_gemm.cpp` - Original C++ implementation using BLAS
- `ring_allgather_gemm.cu` - CUDA implementation using cuBLAS
- `Makefile` - Build configuration for both versions
- `README.md` - This file

## Key Differences in CUDA Implementation

### Matrix Storage Format
- **C++ version**: Uses row-major format (C-style arrays)
- **CUDA version**: Uses column-major format as required by cuBLAS

### Matrix Conversion
The CUDA version converts matrices from row-major to column-major format:

```cpp
// Convert A from row-major to column-major
for (int i = 0; i < m_local; ++i) {
    for (int j = 0; j < K; ++j) {
        int global_i = m_disp + i;
        // Convert from row-major [i][j] to column-major [j][i]
        A[j * m_local + i] = A_full[global_i * K + j];
    }
}
```

### cuBLAS Integration
- Uses `cublasDgemm` for matrix multiplication
- Properly handles column-major matrix layouts
- GPU memory management with error checking

## Building

### Prerequisites
- MPI implementation (OpenMPI, MPICH, etc.)
- CUDA toolkit (for CUDA version)
- BLAS library (for C++ version)
- cuBLAS library (for CUDA version)

### Build Commands

```bash
# Build both versions
make all

# Build only C++ version
make ring_allgather_gemm

# Build only CUDA version
make ring_allgather_gemm_cuda

# Clean build artifacts
make clean
```

### Manual Build Commands

```bash
# C++ version
mpicxx ring_allgather_gemm.cpp -O3 -lblas -fopenmp -o ring_allgather_gemm

# CUDA version
nvcc -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcublas -lcudart -lmpi -O3 -o ring_allgather_gemm_cuda ring_allgather_gemm.cu
```

## Running

### Usage
```bash
mpirun -np P ./ring_allgather_gemm M K N
mpirun -np P ./ring_allgather_gemm_cuda M K N
```

Where:
- `P` is the number of MPI processes
- `M` is the number of rows in matrix A
- `K` is the number of columns in A (and rows in B)
- `N` is the number of columns in B

### Examples

```bash
# Test with 4 processes, 1000×500×800 matrices
mpirun -np 4 ./ring_allgather_gemm_cuda 1000 500 800

# Test with 8 processes, 2000×1000×1500 matrices
mpirun -np 8 ./ring_allgather_gemm_cuda 2000 1000 1500
```

## Testing

The Makefile includes test targets:

```bash
# Test C++ version
make test_cpp

# Test CUDA version
make test_cuda
```

## Performance Considerations

### GPU Memory Management
- Matrices A and C are kept on GPU throughout computation
- B panels are copied to GPU only when needed for computation
- Uses pinned memory for efficient host-device transfers

### MPI Communication
- Non-blocking send/receive for overlapping computation and communication
- B panels are rotated around the ring using MPI_Isend/MPI_Irecv

### cuBLAS Optimization
- Uses default math mode for optimal performance
- Proper leading dimensions for column-major matrices
- Alpha=1.0, Beta=1.0 for C += A×B operation

## Correctness Verification

Both implementations include correctness checks:
- Reference computation on rank 0
- Checksum comparison between distributed and reference results
- Sample value printing for debugging

## Troubleshooting

### Common Issues

1. **CUDA device not found**: Ensure CUDA drivers are installed and GPU is accessible
2. **MPI errors**: Check that MPI is properly installed and configured
3. **cuBLAS errors**: Verify CUDA toolkit and cuBLAS installation
4. **Memory errors**: Ensure sufficient GPU memory for matrix sizes

### Debug Information
- Both versions print local matrix sizes and sample values
- CUDA version includes comprehensive error checking
- Use `make help` for available targets and usage examples 