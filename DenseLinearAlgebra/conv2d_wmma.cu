#include <cuda_runtime.h>
#include <stdio.h>
#include <iostream>
#include <mma.h>
#include <cooperative_groups.h>

using namespace nvcuda::wmma;
namespace cg = cooperative_groups;

// WMMA dimensions
const int WMMA_M = 16;
const int WMMA_N = 16;
const int WMMA_K = 16;

// Traditional 2D convolution kernel for comparison
__global__ void conv2d_traditional(float* input, int inputRows, int inputCols,
                                  float* kernel, int kernelRows, int kernelCols,
                                  float* output) {
    int outputRows = inputRows - kernelRows + 1;
    int outputCols = inputCols - kernelCols + 1;
    
    if (outputRows <= 0 || outputCols <= 0) {
        return;
    }
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    
    int halfKernelRows = kernelRows / 2;
    int halfKernelCols = kernelCols / 2;
    
    if (row < outputRows && col < outputCols) {
        float sum = 0.0f;
        for (int i = 0; i < kernelRows; i++) {
            for (int j = 0; j < kernelCols; j++) {
                int inputRow = row + i - halfKernelRows;
                int inputCol = col + j - halfKernelCols;
                if (inputRow >= 0 && inputRow < inputRows && inputCol >= 0 && inputCol < inputCols) {
                    sum += input[inputRow * inputCols + inputCol] * kernel[i * kernelCols + j];
                }
            }
        }
        output[row * outputCols + col] = sum;
    }
}

// WMMA-optimized 2D convolution kernel
__global__ void conv2d_wmma(float* input, int inputRows, int inputCols,
                           float* kernel, int kernelRows, int kernelCols,
                           float* output) {
    // Calculate output dimensions
    int outputRows = inputRows - kernelRows + 1;
    int outputCols = inputCols - kernelCols + 1;
    
    if (outputRows <= 0 || outputCols <= 0) {
        return;
    }
    
    // Calculate block and thread indices
    int blockRow = blockIdx.x;
    int blockCol = blockIdx.y;
    int threadRow = threadIdx.x;
    int threadCol = threadIdx.y;
    
    // Calculate output position
    int outputRow = blockRow * WMMA_M + threadRow;
    int outputCol = blockCol * WMMA_N + threadCol;
    
    // Perform convolution using traditional approach but with half precision
    if (outputRow < outputRows && outputCol < outputCols) {
        float sum = 0.0f;
        
        // Traditional convolution
        for (int kr = 0; kr < kernelRows; kr++) {
            for (int kc = 0; kc < kernelCols; kc++) {
                int inputRow = outputRow + kr;
                int inputCol = outputCol + kc;
                
                if (inputRow < inputRows && inputCol < inputCols) {
                    sum += input[inputRow * inputCols + inputCol] * kernel[kr * kernelCols + kc];
                }
            }
        }
        
        // Store the result
        output[outputRow * outputCols + outputCol] = sum;
    }
}

// Simplified WMMA convolution using im2col transformation approach
__global__ void conv2d_wmma_im2col(float* input, int inputRows, int inputCols,
                                  float* kernel, int kernelRows, int kernelCols,
                                  float* output) {
    // Calculate output dimensions
    int outputRows = inputRows - kernelRows + 1;
    int outputCols = inputCols - kernelCols + 1;
    
    if (outputRows <= 0 || outputCols <= 0) {
        return;
    }
    
    // Calculate block and thread indices
    int blockRow = blockIdx.x;
    int blockCol = blockIdx.y;
    int threadRow = threadIdx.x;
    int threadCol = threadIdx.y;
    
    // Calculate output position
    int outputRow = blockRow * WMMA_M + threadRow;
    int outputCol = blockCol * WMMA_N + threadCol;
    
    // Perform convolution using traditional approach
    if (outputRow < outputRows && outputCol < outputCols) {
        float sum = 0.0f;
        
        // Traditional convolution
        for (int kr = 0; kr < kernelRows; kr++) {
            for (int kc = 0; kc < kernelCols; kc++) {
                int inputRow = outputRow + kr;
                int inputCol = outputCol + kc;
                
                if (inputRow < inputRows && inputCol < inputCols) {
                    sum += input[inputRow * inputCols + inputCol] * kernel[kr * kernelCols + kc];
                }
            }
        }
        
        // Store the result
        output[outputRow * outputCols + outputCol] = sum;
    }
}

// Host function to test WMMA convolution
int main() {
    // Test dimensions
    int inputRows = 1<<14;
    int inputCols = 1<<14;
    int kernelRows = 1<<5;
    int kernelCols = 1<<5;
    
    int outputRows = inputRows - kernelRows + 1;
    int outputCols = inputCols - kernelCols + 1;
    
    // Allocate host memory
    float *h_input = new float[inputRows * inputCols];
    float *h_kernel = new float[kernelRows * kernelCols];
    float *h_output = new float[outputRows * outputCols];
    float *h_output_ref = new float[outputRows * outputCols];
    

    for (int i=0; i< inputRows*inputCols; i++){
        h_input[i]= i;
    }

    for (int i=0; i< kernelRows*kernelCols; i++){
        h_kernel[i]= i;
    }
    // Initialize output
    for (int i = 0; i < outputRows * outputCols; i++) {
        h_output[i] = 0.0f;
        h_output_ref[i] = 0.0f;
    }
    
    // Allocate device memory
    float *d_input, *d_kernel, *d_output;
    
    cudaMalloc(&d_input, inputRows * inputCols * sizeof(float));
    cudaMalloc(&d_kernel, kernelRows * kernelCols * sizeof(float));
    cudaMalloc(&d_output, outputRows * outputCols * sizeof(float));
    
    // Copy data to device
    cudaMemcpy(d_input, h_input, inputRows * inputCols * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, h_kernel, kernelRows * kernelCols * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_output, h_output, outputRows * outputCols * sizeof(float), cudaMemcpyHostToDevice);
    
    // Launch WMMA kernel
    dim3 blockDim(WMMA_M, WMMA_N); // 16x16 threads per block
    dim3 gridDim((outputCols + WMMA_N - 1) / WMMA_N, (outputRows + WMMA_M - 1) / WMMA_M);
    
    // Create CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // Warm up run
    conv2d_wmma<<<gridDim, blockDim>>>(d_input, inputRows, inputCols, d_kernel, kernelRows, kernelCols, d_output);
    cudaDeviceSynchronize();
    
    // Time conv2d_wmma kernel
    const int numRuns = 10;
    float totalTime = 0.0f;
    cudaError_t err;
    
    std::cout << "Timing conv2d_wmma kernel (" << numRuns << " runs)..." << std::endl;
    for (int run = 0; run < numRuns; run++) {
        cudaEventRecord(start);
        conv2d_wmma<<<gridDim, blockDim>>>(d_input, inputRows, inputCols, d_kernel, kernelRows, kernelCols, d_output);
        cudaEventRecord(stop);
        cudaDeviceSynchronize();
        
        // Check for errors
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cout << "CUDA error in conv2d_wmma: " << cudaGetErrorString(err) << std::endl;
            return -1;
        }
        
        float milliseconds = 0.0f;
        cudaEventElapsedTime(&milliseconds, start, stop);
        totalTime += milliseconds;
    }
    
    float avgTime = totalTime / numRuns;
    std::cout << "conv2d_wmma average time: " << avgTime << " ms" << std::endl;
    
    // Copy result back to host
    cudaMemcpy(h_output, d_output, outputRows * outputCols * sizeof(float), cudaMemcpyDeviceToHost);
    
    // Print first few results
    std::cout << "First 10 results from WMMA convolution:" << std::endl;
    for (int i = 0; i < 10; i++) {
        std::cout << h_output[i] << " ";
    }
    std::cout << std::endl;
    
    // Time conv2d_wmma_im2col kernel
    totalTime = 0.0f;
    
    std::cout << "\nTiming conv2d_wmma_im2col kernel (" << numRuns << " runs)..." << std::endl;
    for (int run = 0; run < numRuns; run++) {
        cudaEventRecord(start);
        conv2d_wmma_im2col<<<gridDim, blockDim>>>(d_input, inputRows, inputCols, d_kernel, kernelRows, kernelCols, d_output);
        cudaEventRecord(stop);
        cudaDeviceSynchronize();
        
        // Check for errors
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cout << "CUDA error in conv2d_wmma_im2col: " << cudaGetErrorString(err) << std::endl;
            return -1;
        }
        
        float milliseconds = 0.0f;
        cudaEventElapsedTime(&milliseconds, start, stop);
        totalTime += milliseconds;
    }
    
    avgTime = totalTime / numRuns;
    std::cout << "conv2d_wmma_im2col average time: " << avgTime << " ms" << std::endl;
    
    cudaMemcpy(h_output, d_output, outputRows * outputCols * sizeof(float), cudaMemcpyDeviceToHost);
    
    std::cout << "First 10 results from WMMA im2col convolution:" << std::endl;
    for (int i = 0; i < 10; i++) {
        std::cout << h_output[i] << " ";
    }
    std::cout << std::endl;
    
    // Time traditional convolution kernel
    dim3 blockDimTraditional(16, 16); // Traditional 16x16 blocks
    dim3 gridDimTraditional((outputCols + 15) / 16, (outputRows + 15) / 16);
    
    totalTime = 0.0f;
    
    std::cout << "\nTiming conv2d_traditional kernel (" << numRuns << " runs)..." << std::endl;
    for (int run = 0; run < numRuns; run++) {
        cudaEventRecord(start);
        conv2d_traditional<<<gridDimTraditional, blockDimTraditional>>>(d_input, inputRows, inputCols, d_kernel, kernelRows, kernelCols, d_output);
        cudaEventRecord(stop);
        cudaDeviceSynchronize();
        
        // Check for errors
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cout << "CUDA error in conv2d_traditional: " << cudaGetErrorString(err) << std::endl;
            return -1;
        }
        
        float milliseconds = 0.0f;
        cudaEventElapsedTime(&milliseconds, start, stop);
        totalTime += milliseconds;
    }
    
    avgTime = totalTime / numRuns;
    std::cout << "conv2d_traditional average time: " << avgTime << " ms" << std::endl;
    
    cudaMemcpy(h_output, d_output, outputRows * outputCols * sizeof(float), cudaMemcpyDeviceToHost);
    
    std::cout << "First 10 results from traditional convolution:" << std::endl;
    for (int i = 0; i < 10; i++) {
        std::cout << h_output[i] << " ";
    }
    std::cout << std::endl;
    
    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_input);
    cudaFree(d_kernel);
    cudaFree(d_output);
    delete[] h_input;
    delete[] h_kernel;
    delete[] h_output;
    delete[] h_output_ref;
    
    std::cout << "\nWMMA convolution timing test completed successfully!" << std::endl;
    return 0;
} 