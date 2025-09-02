# WMMA-Optimized 2D Convolution

This project demonstrates how to use NVIDIA's WMMA (Warp Matrix Multiply Accumulate) tensor cores to accelerate 2D convolution operations. The implementation transforms convolution into matrix multiplication, which can be efficiently computed using tensor cores.

## Overview

WMMA (Warp Matrix Multiply Accumulate) is NVIDIA's programming interface for tensor cores, which are specialized hardware units designed for matrix multiplication operations. By transforming 2D convolution into matrix multiplication, we can leverage these tensor cores for significant performance improvements.

## Key Features

- **Multiple WMMA Implementations**: Different approaches to using tensor cores for convolution
- **Performance Comparison**: Benchmarking against traditional GPU implementations
- **Validation**: CPU reference implementation for result verification
- **Optimized Memory Access**: Shared memory usage and proper boundary handling

## Implementations

### 1. Basic WMMA Convolution (`conv2DWMMA`)
- Direct use of WMMA fragments for matrix multiplication
- Converts input and kernel to half precision for tensor cores
- Uses 16x16 blocks to match tensor core requirements

### 2. Corrected WMMA Convolution (`conv2DWMMACorrected`)
- Improved boundary handling and memory access patterns
- Better shared memory utilization
- More accurate convolution computation

### 3. WMMA Matrix Multiplication (`conv2DWMMAMatrixMul`)
- Transforms convolution into explicit matrix multiplication
- Uses tensor cores for the core computation
- Optimized for larger kernel sizes

### 4. WMMA Im2Col Transformation (`conv2DWMMAIm2Col`)
- Implements the im2col transformation to convert convolution to matrix multiplication
- Most efficient for larger inputs and kernels
- Proper handling of edge cases

## Requirements

- CUDA Toolkit 10.0 or higher
- GPU with compute capability 7.0 or higher (Volta, Turing, Ampere, or newer)
- Tensor cores support (required for WMMA)

## Compilation

```bash
# Build all executables
make all

# Build specific executable
make kernel_apply
make test_wmma_conv

# Check GPU capabilities
make check_device
```

## Usage

### Running the Kernel Test
```bash
make run_kernel
```
This runs the original kernelApply.cu with all convolution implementations including WMMA versions.

### Running the WMMA Test
```bash
make run_test
```
This runs a comprehensive test comparing different WMMA implementations with CPU reference.

## Performance Considerations

### Tensor Core Requirements
- **Compute Capability**: 7.0+ (Volta, Turing, Ampere, Hopper)
- **Memory Alignment**: Input and kernel data should be properly aligned
- **Precision**: Tensor cores work with half precision (FP16) internally

### Optimization Strategies
1. **Block Size**: Use 16x16 blocks to match tensor core matrix dimensions
2. **Memory Coalescing**: Ensure proper memory access patterns
3. **Shared Memory**: Use shared memory for frequently accessed data
4. **Boundary Handling**: Proper handling of edge cases and padding

### Memory Layout
- Input data: Row-major layout for efficient access
- Kernel data: Converted to half precision for tensor cores
- Output data: Properly aligned for efficient writes

## Algorithm Details

### Convolution to Matrix Multiplication Transformation

The key insight is that 2D convolution can be transformed into matrix multiplication:

1. **Im2Col Transformation**: Convert input patches into columns
2. **Kernel Flattening**: Reshape kernel into a matrix
3. **Matrix Multiplication**: Use tensor cores for the computation
4. **Result Reshaping**: Convert output back to proper format

### WMMA Fragment Usage

```cpp
// Declare WMMA fragments
fragment<matrix_a, 16, 16, 16, half, row_major> a_frag;
fragment<matrix_b, 16, 16, 16, half, col_major> b_frag;
fragment<accumulator, 16, 16, 16, float> c_frag;

// Load data into fragments
load_matrix_sync(a_frag, input_ptr, stride);
load_matrix_sync(b_frag, kernel_ptr, stride);

// Perform matrix multiplication using tensor cores
mma_sync(c_frag, a_frag, b_frag, c_frag);

// Store result
store_matrix_sync(output_ptr, c_frag, stride, mem_row_major);
```

## Benchmarking Results

The implementations provide different performance characteristics:

- **Traditional GPU**: Good for small kernels, limited by memory bandwidth
- **WMMA Basic**: Significant speedup for larger kernels
- **WMMA Corrected**: Better accuracy with maintained performance
- **WMMA Matrix Mul**: Optimal for very large inputs
- **WMMA Im2Col**: Best for large kernels and inputs

## Limitations

1. **Precision**: Tensor cores use half precision internally
2. **Kernel Size**: Optimal for 16x16 or larger kernels
3. **Memory**: Requires more memory for im2col transformation
4. **Complexity**: More complex implementation than traditional convolution

## Future Improvements

1. **Mixed Precision**: Combine FP16 and FP32 for better accuracy
2. **Kernel Fusion**: Combine convolution with other operations
3. **Dynamic Kernel Sizes**: Support for variable kernel dimensions
4. **Multi-GPU**: Extend to multiple GPU systems

## References

- [NVIDIA WMMA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#wmma)
- [Tensor Core Programming](https://developer.nvidia.com/tensor-cores)
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)

## License

This project is provided as educational material for learning CUDA programming and tensor core optimization techniques. 