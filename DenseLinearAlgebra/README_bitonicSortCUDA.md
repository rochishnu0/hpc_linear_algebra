# CUDA Bitonic Sort - Isolated Implementation

This is a standalone CUDA implementation of the bitonic sort algorithm, extracted and simplified from the NVIDIA cuda-samples repository.

## Overview

Bitonic sort is a parallel sorting algorithm that works well on GPU architectures. It has O(log² n) time complexity and is particularly efficient for sorting batches of short to mid-sized arrays.

## Key Features

- **Shared Memory Optimization**: Uses shared memory for arrays ≤ 1024 elements
- **Large Array Support**: Handles arrays larger than shared memory limit (up to millions of elements)
- **Key-Value Pairs**: Supports sorting key-value pairs (useful for index preservation)
- **Power-of-2 Arrays**: Optimized for arrays with power-of-2 lengths
- **Ascending/Descending**: Configurable sort direction
- **Error Checking**: Validates array length requirements
- **Multi-Level Approach**: Combines shared and global memory operations

## Algorithm Structure

### Core Components

1. **Comparator Function**: Swaps elements based on sort direction
2. **bitonicSortShared Kernel**: Main sorting kernel for small arrays (≤ 1024 elements)
3. **bitonicSortShared1 Kernel**: Bottom-level sorting for large arrays
4. **bitonicMergeGlobal Kernel**: Global memory operations for large arrays
5. **bitonicMergeShared Kernel**: Shared memory merge operations
6. **Main Interface**: `bitonicSort()` function that orchestrates the sorting

### Bitonic Sort Steps

1. **Create Bitonic Sequence**: Build sequences that first increase then decrease
2. **Recursive Sorting**: Sort the bitonic sequences recursively
3. **Bitonic Merge**: Merge sorted sequences using bitonic merge operations

### Large Array Handling

For arrays larger than the shared memory limit (1024 elements), the algorithm uses a multi-level approach:

1. **Subarray Sorting**: Sort 1024-element subarrays in shared memory
2. **Bitonic Merge**: Perform bitonic merge operations across subarrays
3. **Global Memory Operations**: Use global memory for large stride operations
4. **Shared Memory Operations**: Use shared memory for small stride operations

## Usage

### Compilation
```bash
make all
```

### Running
```bash
make run
```

### Cleanup
```bash
make clean
```

## Code Structure

### Main Functions

- `bitonicSort()`: Main interface function with large array support
- `bitonicSortShared()`: CUDA kernel for small arrays (≤ 1024 elements)
- `bitonicSortShared1()`: CUDA kernel for large array subarrays
- `bitonicMergeGlobal()`: CUDA kernel for global memory operations
- `bitonicMergeShared()`: CUDA kernel for shared memory merge operations
- `Comparator()`: Device function for element comparison

### Key Optimizations

1. **Shared Memory Usage**: Reduces global memory access for small arrays
2. **Multi-Level Approach**: Combines shared and global memory efficiently
3. **Cooperative Groups**: Efficient thread synchronization
4. **Memory Access Patterns**: Optimized for GPU memory hierarchy
5. **Batch Processing**: Supports multiple arrays simultaneously
6. **Adaptive Kernel Selection**: Chooses optimal kernel based on array size

## Supported Array Sizes

| Array Size | Memory Usage | Kernel Used |
|------------|--------------|-------------|
| ≤ 1024 | Shared memory | `bitonicSortShared` |
| 1025 - 2048 | Shared + Global | `bitonicSortShared1` + `bitonicMergeShared` |
| > 2048 | Multi-level | All kernels combined |

## Limitations

- **Power-of-2 Requirement**: Array length must be a power of 2
- **Memory Requirements**: Large arrays require significant GPU memory
- **CUDA Architecture**: Requires CUDA compute capability 6.0+

## Performance Characteristics

- **Time Complexity**: O(log² n)
- **Space Complexity**: O(n)
- **Parallel Efficiency**: Excellent for GPU architectures
- **Memory Bandwidth**: Optimized for high memory bandwidth utilization
- **Scalability**: Handles arrays from 2 to millions of elements

## Comparison with CPU Version

| Aspect | CPU Version | CUDA Version |
|--------|-------------|--------------|
| **Parallelism** | Sequential | Massively parallel |
| **Memory** | Cache-based | Shared + Global memory |
| **Performance** | O(n log n) | O(log² n) parallel |
| **Scalability** | Limited | Excellent for large arrays |
| **Complexity** | Simple recursive | Optimized for GPU |
| **Array Size** | Limited by RAM | Limited by GPU memory |

## Example Output

```
Original array: 847 234 567 123 890 456 789 321 ...
Sorted array: 123 234 321 456 567 789 847 890 ...
✓ Array is correctly sorted!
Sorting time: 1245 microseconds
Array size: 8192 elements
```

## Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit (version 10.0 or later)
- C++14 compiler support
- GPU with compute capability 6.0+

## Future Enhancements

1. **Non-Power-of-2**: Support for arbitrary array lengths
2. **Multiple Data Types**: Template-based implementation
3. **Performance Profiling**: Detailed timing and memory usage analysis
4. **Memory Optimization**: Further memory access pattern optimizations
5. **Multi-GPU Support**: Distributed sorting across multiple GPUs 