# CUDA Bitonic Sort Implementation

This repository contains CUDA implementations of the bitonic sort algorithm, a parallel sorting algorithm that works well on GPU architectures.

## Files

- `bitonicSort.cpp` - Original CPU implementation for reference
- `bitonicSort.cu` - Basic CUDA implementation
- `bitonicSortOptimized.cu` - Optimized CUDA implementation with shared memory
- `Makefile` - Build configuration
- `README.md` - This file

## Algorithm Overview

Bitonic sort is a parallel sorting algorithm that works by:
1. Creating a bitonic sequence (a sequence that first increases then decreases)
2. Recursively sorting the bitonic sequence
3. Merging the sorted sequences

The algorithm has O(log² n) time complexity and is well-suited for parallel execution on GPUs.

## CUDA Implementations

### Basic Implementation (`bitonicSort.cu`)
- Uses global memory for all operations
- Implements the recursive bitonic sort algorithm
- Suitable for understanding the algorithm structure

### Optimized Implementation (`bitonicSortOptimized.cu`)
- Uses shared memory for better performance
- Implements a more efficient parallel version
- Includes performance measurement and testing with multiple array sizes
- Tests arrays of sizes: 1024, 4096, 16384, 65536

## Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit (version 10.0 or later recommended)
- C++ compiler (gcc/g++)

## Building

To build both implementations:
```bash
make all
```

To build only the basic version:
```bash
make bitonicSort
```

To build only the optimized version:
```bash
make bitonicSortOptimized
```

## Running

To run both implementations:
```bash
make run
```

To run only the basic version:
```bash
make run-basic
```

To run only the optimized version:
```bash
make run-optimized
```

## Output

The optimized version will show:
- GPU device information
- Original and sorted data (first 20 elements)
- Sorting verification
- Execution time for different array sizes

Example output:
```
Using device: NVIDIA GeForce RTX 3080
Compute capability: 8.6
Global memory: 10240 MB

Testing with N = 1024
================================
Original data (first 20 elements): 123 456 789 ...
Sorted data (first 20 elements): 1 2 3 4 5 ...
✓ Array is correctly sorted!
GPU execution time: 0.123 ms
```

## Key Features

1. **Parallel Execution**: Both implementations leverage GPU parallelism
2. **Memory Management**: Proper CUDA memory allocation and deallocation
3. **Error Handling**: CUDA error checking for robust execution
4. **Performance Measurement**: Built-in timing for performance analysis
5. **Verification**: Automatic verification of sorting correctness

## Performance Considerations

- The optimized version uses shared memory for better performance
- Array sizes should be powers of 2 for optimal bitonic sort performance
- Larger arrays benefit more from GPU parallelism
- The algorithm has O(log² n) complexity

## Troubleshooting

If you encounter compilation errors:
1. Ensure CUDA Toolkit is properly installed
2. Check that your GPU supports the specified compute capability (sm_60)
3. Verify that nvcc is in your PATH

For runtime errors:
1. Check that your GPU has sufficient memory for the array size
2. Ensure CUDA drivers are up to date
3. Verify that the GPU is not being used by other processes

## License

This implementation is provided for educational and research purposes. 