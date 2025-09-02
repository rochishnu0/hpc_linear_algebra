#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

__global__ void scanInclusive(float *input, float *output, int n)
{
    __shared__ float sharedData[256];
    int tid = threadIdx.x;
    int idx = blockDim.x * blockIdx.x + tid;

    // load data
    sharedData[tid] = (idx < n) ? input[idx] : 0;
    __syncthreads();

    // Up- sweep phase
    for (int stride = 1; stride < blockDim.x; stride *= 2)
    {
        int index = (tid + 1) * 2 * stride - 1;
        if (index < blockDim.x)
        {
            sharedData[index] += sharedData[index - stride];
        }
        __syncthreads();
    }
    // Down-sweep phase
    sharedData[blockDim.x - 1] = 0;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        int index = (tid + 1) * 2 * stride - 1;
        if (index < blockDim.x)
        {
            float temp = sharedData[index];
            sharedData[index] += sharedData[index - stride];
            sharedData[index - stride] = temp;
        }
        __syncthreads();
    }
    if (idx < n)
    {
        output[idx] = sharedData[tid];
    }
}

int main()
{
    const int N = 256;  // Array size ≤ 256
    const int blockSize = 256;
    const int numBlocks = (N + blockSize - 1) / blockSize;
    
    // Host arrays
    float *h_input = (float*)malloc(N * sizeof(float));
    float *h_output = (float*)malloc(N * sizeof(float));
    float *h_expected = (float*)malloc(N * sizeof(float));
    
    // Initialize input array with values 1, 2, 3, ..., N
    for (int i = 0; i < N; i++) {
        h_input[i] = i + 1;
    }
    
    // Calculate expected inclusive scan on CPU
    h_expected[0] = h_input[0];
    for (int i = 1; i < N; i++) {
        h_expected[i] = h_expected[i-1] + h_input[i];
    }
    
    // Device arrays
    float *d_input, *d_output;
    cudaMalloc(&d_input, N * sizeof(float));
    cudaMalloc(&d_output, N * sizeof(float));
    
    // Copy input to device
    cudaMemcpy(d_input, h_input, N * sizeof(float), cudaMemcpyHostToDevice);
    
    // Launch kernel
    scanInclusive<<<numBlocks, blockSize>>>(d_input, d_output, N);
    
    // Copy result back to host
    cudaMemcpy(h_output, d_output, N * sizeof(float), cudaMemcpyDeviceToHost);
    
    // Check for CUDA errors
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(error));
        return -1;
    }
    
    // Verify results
    bool correct = true;
    printf("Testing scanInclusive with array size %d:\n", N);
    printf("Input array (first 10 elements): ");
    for (int i = 0; i < 10; i++) {
        printf("%.0f ", h_input[i]);
    }
    printf("...\n");
    
    printf("Expected output (first 10 elements): ");
    for (int i = 0; i < 10; i++) {
        printf("%.0f ", h_expected[i]);
    }
    printf("...\n");
    
    printf("GPU output (first 10 elements): ");
    for (int i = 0; i < 10; i++) {
        printf("%.0f ", h_output[i]);
    }
    printf("...\n");
    
    // Check all elements
    for (int i = 0; i < N; i++) {
        if (fabs(h_output[i] - h_expected[i]) > 1e-5) {
            printf("Mismatch at index %d: expected %.0f, got %.0f\n", 
                   i, h_expected[i], h_output[i]);
            correct = false;
            break;
        }
    }
    
    if (correct) {
        printf("✓ Test PASSED! All results are correct.\n");
    } else {
        printf("✗ Test FAILED! Results are incorrect.\n");
    }
    
    // Cleanup
    free(h_input);
    free(h_output);
    free(h_expected);
    cudaFree(d_input);
    cudaFree(d_output);
    
    return 0;
}
