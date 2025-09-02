# CUDA Parallel Array Sum

This program demonstrates how to calculate the sum of a one-dimensional array using CUDA parallel reduction.

## Features

- **Parallel Reduction**: Uses CUDA shared memory for efficient parallel reduction
- **Two-Pass Algorithm**: Handles arrays larger than a single block by using multiple reduction passes
- **CPU Verification**: Includes a CPU implementation for result verification
- **Random Data**: Generates random test data for demonstration

## Algorithm

The program uses a parallel reduction algorithm:

1. **Data Loading**: Each thread loads data into shared memory
2. **Parallel Reduction**: Threads work in pairs to reduce data in shared memory
3. **Block Results**: Each block produces a partial sum
4. **Final Reduction**: If multiple blocks exist, a second pass combines all partial sums

## Compilation

Make sure you have CUDA toolkit installed, then compile using:

```bash
make
```

Or manually with:

```bash
nvcc -O3 -arch=sm_60 -o parallelSum parallelSum.cu
```

## Usage

Run the program:

```bash
make run
```

Or directly:

```bash
./parallelSum
```

## Output

The program will output:
- CPU sum (for verification)
- GPU sum (parallel calculation)
- Verification status (PASSED/FAILED)

## Parameters

You can modify these parameters in the source code:
- `N`: Array size (default: 1,000,000)
- `blockSize`: Threads per block (default: 256)
- Data range: Random values between 0-99

## Requirements

- NVIDIA GPU with CUDA support
- CUDA toolkit installed
- Linux/Windows/macOS with CUDA support

## Performance

The GPU implementation should be significantly faster than CPU for large arrays due to:
- Parallel processing across thousands of threads
- Shared memory optimization
- Memory coalescing 