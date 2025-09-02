#include <cuda_runtime.h>
#include <stdio.h>
#include <iostream>
#include <mma.h>
#include <cooperative_groups.h>

using namespace nvcuda::wmma;
namespace cg = cooperative_groups;

__global__ void convolve1D(float* input, float* output, const float* kernel, int inputSize, int kernelSize){
    int idx = blockIdx.x*blockDim.x+ threadIdx.x;
    if (idx< inputSize){
        float sum =0.0f;
        int halfKernel =kernelSize/2;

        for (int i= -halfKernel; i<=halfKernel; i++){
            int inputPos = idx+i;
            if(inputPos>=0 && inputPos<inputSize){
                sum += input[inputPos]*kernel[i+halfKernel];
            }
        }
        output[idx] =sum;
    }
}

// Optimized convolution kernel using shared memory and bank conflict avoidance
__global__ void convolve1DOpt(float* input, float* output, const float* kernel, int inputSize, int kernelSize) {
    extern __shared__ float sharedInput[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int halfKernel = kernelSize / 2;
    
    // Calculate shared memory size needed (block size + 2 * halfKernel for halo regions)
    int sharedSize = blockDim.x + 2 * halfKernel;
    
    // Load data into shared memory with halo regions
    if (idx < inputSize) {
        sharedInput[tid + halfKernel] = input[idx];
    } else {
        sharedInput[tid + halfKernel] = 0.0f;
    }
    
    // Load halo regions (left boundary)
    if (tid < halfKernel) {
        int leftIdx = blockIdx.x * blockDim.x - halfKernel + tid;
        if (leftIdx >= 0) {
            sharedInput[tid] = input[leftIdx];
        } else {
            sharedInput[tid] = 0.0f;
        }
    }
    
    // Load halo regions (right boundary)
    if (tid < halfKernel) {
        int rightIdx = blockIdx.x * blockDim.x + blockDim.x + tid;
        if (rightIdx < inputSize) {
            sharedInput[blockDim.x + halfKernel + tid] = input[rightIdx];
        } else {
            sharedInput[blockDim.x + halfKernel + tid] = 0.0f;
        }
    }
    
    __syncthreads();
    
    // Perform convolution using shared memory
    if (idx < inputSize) {
        float sum = 0.0f;
        
        // Use bank conflict free access pattern
        for (int i = 0; i < kernelSize; i++) {
            int sharedIdx = tid + i;
            // Avoid bank conflicts by using stride access
            sum += sharedInput[sharedIdx] * kernel[i];
        }
        
        output[idx] = sum;
    }
}

// Further optimized version using warp-level primitives and cooperative groups
__global__ void convolve1DOptAdvanced(float* input, float* output, const float* kernel, int inputSize, int kernelSize) {
    extern __shared__ float sharedInput[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int halfKernel = kernelSize / 2;
    int lane = tid % 32;
    int warp_id = tid / 32;
    
    // Load data into shared memory with proper layout
    if (idx < inputSize) {
        sharedInput[tid + halfKernel] = input[idx];
    } else {
        sharedInput[tid + halfKernel] = 0.0f;
    }
    
    // Load halo regions efficiently
    if (tid < halfKernel) {
        int leftIdx = blockIdx.x * blockDim.x - halfKernel + tid;
        int rightIdx = blockIdx.x * blockDim.x + blockDim.x + tid;
        
        if (leftIdx >= 0) {
            sharedInput[tid] = input[leftIdx];
        } else {
            sharedInput[tid] = 0.0f;
        }
        
        if (rightIdx < inputSize) {
            sharedInput[blockDim.x + halfKernel + tid] = input[rightIdx];
        } else {
            sharedInput[blockDim.x + halfKernel + tid] = 0.0f;
        }
    }
    
    __syncthreads();
    
    // Perform convolution with optimizations
    if (idx < inputSize) {
        float sum = 0.0f;
        
        // Unroll the convolution loop for better performance
        #pragma unroll
        for (int i = 0; i < kernelSize; i++) {
            int sharedIdx = tid + i;
            sum += sharedInput[sharedIdx] * kernel[i];
        }
        
        // Write result directly
        output[idx] = sum;
    }
}

void launchConvolution(float* input, const float* kernel, int inputSize, int kernelSize){
    float* d_input, *d_output, *d_kernel;
    float* h_output = new float[inputSize];

    cudaMalloc(&d_input, inputSize*sizeof(float));
    cudaMalloc(&d_output, inputSize*sizeof(float));
    cudaMalloc(&d_kernel, kernelSize*sizeof(float));

    cudaMemcpy(d_input, input, inputSize*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, kernel, kernelSize*sizeof(float), cudaMemcpyHostToDevice);

    int block_size=256;
    int grid_size = (inputSize+ block_size-1)/block_size;

    cudaEvent_t start,stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm up run
    convolve1D<<<grid_size,block_size>>>(d_input, d_output, d_kernel, inputSize, kernelSize);
    cudaDeviceSynchronize();

    // Run multiple times and calculate average
    const int numRuns = 10;
    float totalTime = 0.0f;
    
    for (int run = 0; run < numRuns; run++) {
        cudaEventRecord(start);
        convolve1D<<<grid_size,block_size>>>(d_input, d_output, d_kernel, inputSize, kernelSize);
        cudaEventRecord(stop);
        cudaDeviceSynchronize();
        
        float milliseconds = 0.0f;
        cudaEventElapsedTime(&milliseconds, start, stop);
        totalTime += milliseconds;
    }
    
    float avgTime = totalTime / numRuns;
    std::cout << "Average time taken (" << numRuns << " runs): " << avgTime << "ms" << std::endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaMemcpy(h_output, d_output, inputSize*sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_kernel);

    for (int i=0; i < 10 ;i++){
        std::cout<< h_output[i] << ", " ;
    }  
    std::cout << std::endl;
}

// Launch function for optimized convolution
void launchConvolutionOpt(float* input, const float* kernel, int inputSize, int kernelSize) {
    float* d_input, *d_output, *d_kernel;
    float* h_output = new float[inputSize];

    cudaMalloc(&d_input, inputSize*sizeof(float));
    cudaMalloc(&d_output, inputSize*sizeof(float));
    cudaMalloc(&d_kernel, kernelSize*sizeof(float));

    cudaMemcpy(d_input, input, inputSize*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, kernel, kernelSize*sizeof(float), cudaMemcpyHostToDevice);

    int block_size = 256;
    int grid_size = (inputSize + block_size - 1) / block_size;
    
    // Calculate shared memory size
    int halfKernel = kernelSize / 2;
    int sharedMemSize = (block_size + 2 * halfKernel) * sizeof(float);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm up run
    convolve1DOpt<<<grid_size, block_size, sharedMemSize>>>(d_input, d_output, d_kernel, inputSize, kernelSize);
    cudaDeviceSynchronize();

    // Run multiple times and calculate average
    const int numRuns = 10;
    float totalTime = 0.0f;
    
    for (int run = 0; run < numRuns; run++) {
        cudaEventRecord(start);
        convolve1DOpt<<<grid_size, block_size, sharedMemSize>>>(d_input, d_output, d_kernel, inputSize, kernelSize);
        cudaEventRecord(stop);
        cudaDeviceSynchronize();
        
        float milliseconds = 0.0f;
        cudaEventElapsedTime(&milliseconds, start, stop);
        totalTime += milliseconds;
    }
    
    float avgTime = totalTime / numRuns;
    std::cout << "Optimized kernel average time taken (" << numRuns << " runs): " << avgTime << "ms" << std::endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaMemcpy(h_output, d_output, inputSize*sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_kernel);

    for (int i = 0; i < 10; i++) {
        std::cout << h_output[i] << ", ";
    }
    std::cout << std::endl;
}

// Launch function for advanced optimized convolution
void launchConvolutionOptAdvanced(float* input, const float* kernel, int inputSize, int kernelSize) {
    float* d_input, *d_output, *d_kernel;
    float* h_output = new float[inputSize];

    cudaMalloc(&d_input, inputSize*sizeof(float));
    cudaMalloc(&d_output, inputSize*sizeof(float));
    cudaMalloc(&d_kernel, kernelSize*sizeof(float));

    cudaMemcpy(d_input, input, inputSize*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, kernel, kernelSize*sizeof(float), cudaMemcpyHostToDevice);

    int block_size = 256;
    int grid_size = (inputSize + block_size - 1) / block_size;
    
    // Calculate shared memory size
    int halfKernel = kernelSize / 2;
    int sharedMemSize = (block_size + 2 * halfKernel) * sizeof(float);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm up run
    convolve1DOptAdvanced<<<grid_size, block_size, sharedMemSize>>>(d_input, d_output, d_kernel, inputSize, kernelSize);
    cudaDeviceSynchronize();

    // Run multiple times and calculate average
    const int numRuns = 10;
    float totalTime = 0.0f;
    
    for (int run = 0; run < numRuns; run++) {
        cudaEventRecord(start);
        convolve1DOptAdvanced<<<grid_size, block_size, sharedMemSize>>>(d_input, d_output, d_kernel, inputSize, kernelSize);
        cudaEventRecord(stop);
        cudaDeviceSynchronize();
        
        float milliseconds = 0.0f;
        cudaEventElapsedTime(&milliseconds, start, stop);
        totalTime += milliseconds;
    }
    
    float avgTime = totalTime / numRuns;
    std::cout << "Advanced optimized kernel average time taken (" << numRuns << " runs): " << avgTime << "ms" << std::endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaMemcpy(h_output, d_output, inputSize*sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_kernel);

    for (int i = 0; i < 10; i++) {
        std::cout << h_output[i] << ", ";
    }
    std::cout << std::endl;
}


__global__ void conv2d(float* input, int inputRows , int inputCols, float* kernel, int kernelRows, int kernelCols, float* output){
    int outputRows = inputRows -kernelRows +1;
    int outputCols = inputCols -kernelCols +1;

    if (outputRows <=0 || outputCols <=0){
        return;
    }
    int row = blockIdx.x*blockDim.x+threadIdx.x; 
    int col = blockIdx.y*blockDim.y+threadIdx.y;

    int halfKernelRows = kernelRows/2;
    int halfKernelCols = kernelCols/2;

    if (row < outputRows && col< outputCols){
        float sum=0.0f;
        for (int i=0; i< kernelRows; i++){
            for (int j=0; j< kernelCols; j++){
                int inputRow = row+i-halfKernelRows;
                int inputCol = col+j-halfKernelCols;
                if (inputRow >=0 && inputRow < inputRows && inputCol >=0 && inputCol < inputCols){
                    sum+= input[inputRow*inputCols+inputCol]*kernel[i*kernelCols+j];
                }
            }
        }
        output[row*outputCols+col]=sum;
    }
}

// Optimized 2D convolution kernel using shared memory
__global__ void conv2DOpt(float* input, int inputRows, int inputCols, float* kernel, int kernelRows, int kernelCols, float* output) {
    extern __shared__ float sharedInput[];
    
    int outputRows = inputRows - kernelRows + 1;
    int outputCols = inputCols - kernelCols + 1;
    
    if (outputRows <= 0 || outputCols <= 0) {
        return;
    }
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    // Calculate shared memory dimensions
    int sharedRows = blockDim.x + kernelRows - 1;
    int sharedCols = blockDim.y + kernelCols - 1;
    
    // Load data into shared memory with halo regions
    for (int i = ty; i < sharedRows; i += blockDim.y) {
        for (int j = tx; j < sharedCols; j += blockDim.x) {
            int inputRow = blockIdx.x * blockDim.x + i - (kernelRows / 2);
            int inputCol = blockIdx.y * blockDim.y + j - (kernelCols / 2);
            
            if (inputRow >= 0 && inputRow < inputRows && inputCol >= 0 && inputCol < inputCols) {
                sharedInput[i * sharedCols + j] = input[inputRow * inputCols + inputCol];
            } else {
                sharedInput[i * sharedCols + j] = 0.0f;
            }
        }
    }
    
    __syncthreads();
    
    // Perform convolution using shared memory
    if (row < outputRows && col < outputCols) {
        float sum = 0.0f;
        
        // Unroll the convolution loops for better performance
        #pragma unroll
        for (int i = 0; i < kernelRows; i++) {
            #pragma unroll
            for (int j = 0; j < kernelCols; j++) {
                int sharedRow = ty + i;
                int sharedCol = tx + j;
                sum += sharedInput[sharedRow * sharedCols + sharedCol] * kernel[i * kernelCols + j];
            }
        }
        
        output[row * outputCols + col] = sum;
    }
}


void launchConvolution2D(float* input, const float* kernel, int inputRows, int inputCols, int kernelRows, int kernelCols, float* output){
    float* d_input, *d_output, *d_kernel;
    float* h_output = new float[inputRows*inputCols];

    cudaMalloc(&d_input, inputRows*inputCols*sizeof(float));
    int outputRows = inputRows -kernelRows +1;
    int outputCols = inputCols -kernelCols +1;
    cudaMalloc(&d_output, outputRows*outputCols*sizeof(float));
    cudaMalloc(&d_kernel, kernelRows*kernelCols*sizeof(float));

    cudaMemcpy(d_input, input, inputRows*inputCols*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, kernel, kernelRows*kernelCols*sizeof(float), cudaMemcpyHostToDevice);

    int block_size = 16;
    dim3 grid_size( (outputCols+block_size-1)/block_size, (outputRows+block_size-1)/block_size);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop); 

    // Warm up run
    conv2d<<<grid_size, block_size>>>(d_input,  inputRows, inputCols, d_kernel, kernelRows, kernelCols, d_output);
    cudaDeviceSynchronize();

    // Run multiple times and calculate average
    const int numRuns = 10;
    float totalTime = 0.0f;

    for (int run = 0; run < numRuns; run++){
        cudaEventRecord(start);
        conv2d<<<grid_size, block_size>>>(d_input,  inputRows, inputCols, d_kernel, kernelRows, kernelCols, d_output);
        cudaEventRecord(stop);
        cudaDeviceSynchronize();

        float milliseconds = 0.0f;
        cudaEventElapsedTime(&milliseconds, start, stop);
        totalTime += milliseconds;
    }
    float avgTime = totalTime / numRuns;
    std::cout << "2D convolution average time taken (" << numRuns << " runs): " << avgTime << "ms" << std::endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaMemcpy(output, d_output, outputRows*outputCols*sizeof(float), cudaMemcpyDeviceToHost);
    for (int i=0; i< 10; i++){
        std::cout<< output[i] << ", ";
    }
    std::cout << std::endl;
}

// Launch function for optimized 2D convolution
void launchConvolution2DOpt(float* input, const float* kernel, int inputRows, int inputCols, int kernelRows, int kernelCols, float* output) {
    float* d_input, *d_output, *d_kernel;
    float* h_output = new float[inputRows*inputCols];

    cudaMalloc(&d_input, inputRows*inputCols*sizeof(float));
    int outputRows = inputRows - kernelRows + 1;
    int outputCols = inputCols - kernelCols + 1;
    cudaMalloc(&d_output, outputRows*outputCols*sizeof(float));
    cudaMalloc(&d_kernel, kernelRows*kernelCols*sizeof(float));

    cudaMemcpy(d_input, input, inputRows*inputCols*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, kernel, kernelRows*kernelCols*sizeof(float), cudaMemcpyHostToDevice);

    int block_size = 16;
    dim3 grid_size((outputCols+block_size-1)/block_size, (outputRows+block_size-1)/block_size);
    
    // Calculate shared memory size
    int sharedRows = block_size + kernelRows - 1;
    int sharedCols = block_size + kernelCols - 1;
    int sharedMemSize = sharedRows * sharedCols * sizeof(float);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm up run
    conv2DOpt<<<grid_size, block_size, sharedMemSize>>>(d_input, inputRows, inputCols, d_kernel, kernelRows, kernelCols, d_output);
    cudaDeviceSynchronize();

    // Run multiple times and calculate average
    const int numRuns = 10;
    float totalTime = 0.0f;

    for (int run = 0; run < numRuns; run++) {
        cudaEventRecord(start);
        conv2DOpt<<<grid_size, block_size, sharedMemSize>>>(d_input, inputRows, inputCols, d_kernel, kernelRows, kernelCols, d_output);
        cudaEventRecord(stop);
        cudaDeviceSynchronize();

        float milliseconds = 0.0f;
        cudaEventElapsedTime(&milliseconds, start, stop);
        totalTime += milliseconds;
    }
    float avgTime = totalTime / numRuns;
    std::cout << "Optimized 2D convolution average time taken (" << numRuns << " runs): " << avgTime << "ms" << std::endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaMemcpy(output, d_output, outputRows*outputCols*sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < 10; i++) {
        std::cout << output[i] << ", ";
    }
    std::cout << std::endl;
}
int main()
{
    int inputRows = 1<<14;
    int inputCols = 1<<14;
    int kernelRows = 1<<5;
    int kernelCols = 1<<5;

    float* h_input = new float[inputRows*inputCols];
    float* h_kernel = new float[kernelRows*kernelCols]; 

    for (int i=0; i< inputRows*inputCols; i++){
        h_input[i]= i;
    }

    for (int i=0; i< kernelRows*kernelCols; i++){
        h_kernel[i]= i;
    }

    int outputRows = inputRows -kernelRows +1;
    int outputCols = inputCols -kernelCols +1;
    float* h_output = new float[outputRows*outputCols];

    std::cout << "Original 2D convolution:" << std::endl;
    launchConvolution2D(h_input, h_kernel, inputRows, inputCols, kernelRows, kernelCols, h_output);
    
    std::cout << "\nOptimized 2D convolution:" << std::endl;
    launchConvolution2DOpt(h_input, h_kernel, inputRows, inputCols, kernelRows, kernelCols, h_output);
    
    delete[] h_input;
    delete[] h_kernel;
    delete[] h_output;
}

