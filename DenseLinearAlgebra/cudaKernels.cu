// Reduction using cooperative groups 
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>
__global__ void sharedMemoryExample(float* input, float* output, int N){
    __shared__ float sharedData[256];
    int tid = threadIdx.x;
    int idx = tid + blockIdx.x* blockDim.x;
    if (idx< N){
        sharedData[tid]= input[idx];
    }else{
        sharedData[tid] =0.0f;
    }
    __syncthreads();
    if (idx< N){
        output[idx] = sharedData[tid]*2.0f;
    }
}

template<int BLOCK_SIZE>
__global__ void matMul(float* C, float* A, float* B, int wA, int wB){
    __shared__ float sharedA[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float sharedB[BLOCK_SIZE][BLOCK_SIZE];
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int aBegin = wA*BLOCK_SIZE*by;
    int aEnd = aBegin + BLOCK_SIZE -1;
    int aStep = BLOCK_SIZE;
    int bBegin = BLOCK_SIZE*bx;
    int bStep = BLOCK_SIZE*wB;

    float cSub=0;
    for (int a= aBegin, b=bBegin; a<= aEnd, b<= bEnd; a+= aStep, b+= bStep){
        sharedA[ty][tx] = A[a + wA*ty + tx];
        sharedB[ty][tx] = B[b + wB*ty + tx];

        __syncthreads();

        for (int k=0; k< BLOCK_SIZE; k++){
            cSub += sharedA[ty][k]*sharedB[k][tx];
        }
        __syncthreads();
    }
    int c = wB*BLOCK_SIZE*by + BLOCK_SIZE*bx;
    C[c + wB*ty + tx] = cSub;
}

// avoiding bank conflicts 
__global__ void bankConflictFree(float* input, float* output, int N){
    __shared__ float sharedData[256];
    int tid = threadIdx.x;
    int idx = tid + blockIdx.x* blockDim.x;

    if(idx<N){
        sharedData[tid] = input[idx];
    }else{
        sharedData[tid] = 0.0;
    }
    __syncthreads();
    // Process while avoiding bank conflicts
    if(idx< N){
        output[idx] = sharedData[(tid*17)%256];
    }
}


// Basic reduction 
__global__ void reduce0(float* input, float* output, int N){
    __shared__ float sharedData[256];

    int tid = threadIdx.x;
    int idx = tid + blockDim.x*blockIdx.x;

    if (idx< N){
        sharedData[tid] = input[idx];
    }else{
        sharedData[tid] = 0.0;
    }
    __syncthreads();

    // reduce in shared memory 
    for (int s=blockDim.x/2; s>0; s/=2){
        if (tid< s){
            sharedData[tid] += sharedData[tid+s];
        }
        __syncthreads();
    }
        
    if (tid==0){
        output[blockIdx.x]=sharedData[0];
    }
}


__global__ void reduceOptimized(float* input, float* output, int n){
    __shared__ float sharedData[256];
    int tid = threadIdx.x;
    int idx = tid + blockDim.x* blockIdx.x;
    float mySum = (idx<n)?input[idx]:0.0f;
    sharedData[tid] = mySum;

    __syncthreads();

    // Reduction in shared memory 
    for (int s= blockDim.x/2; s >32 ; s>>=1){
        if (tid <s){
            sharedData[tid] = mySum = mySum + sharedData[tid+s];
        }
        __syncthreads();
    }
    // warp level reduction 
    if (tid <32){
        if (blockDim.x>=64){
            mySum = mySum +sharedData[tid+32];
        }
        // shuffle reduction 
        /*
        Initial: [a0, a1, a2, a3, a4, a5, a6, a7, ..., a31]
        Step 1:  [a0+a16, a1+a17, a2+a18, ..., a15+a31]
        Step 2:  [a0+a16+a8+a24, a1+a17+a9+a25, ...]
        ...
        Final:   [sum of all 32 elements]
        */
        for (int offset=16; offset>0; offset /=2){
            mySum += __shfl_down_sync(0xffffffff, mySum, offset);
        }
    }
    if (tid==0){
        output[blockIdx.x]=mySum;
    }
}

__global__ void scanExclusive(float *input, float *output, int n)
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


namespace cg = cooperative_groups;

__global__ void cooperativeGroupsExample(float* input, float* output, int n){
    cg::thread_block cta = cg::this_thread_block();
    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    int tid = cta.thread_rank();
    int idx = blockIdx.x*blockDim.x + tid;

    float myValue = (idx<n)?input[idx]:0.0f;
    
    // Step 1: Reduce within warp using shuffle
    for (int offset = 16; offset > 0; offset /= 2){
        myValue += tile32.shfl_down(myValue, offset);
    }
    
    // Step 2: Each warp's first thread writes to shared memory
    __shared__ float warp_sums[8]; // Assuming max 256 threads = 8 warps
    
    if (tile32.thread_rank() == 0) {
        warp_sums[tile32.meta_group_rank()] = myValue;
    }
    
    cta.sync(); // Synchronize all threads in block
    
    // Step 3: First warp reduces the warp sums
    if (tile32.meta_group_rank() == 0) {
        float warp_sum = warp_sums[tile32.thread_rank()];
        
        // Reduce within the first warp
        for (int offset = 16; offset > 0; offset /= 2) {
            warp_sum += tile32.shfl_down(warp_sum, offset);
        }
        
        // First thread writes the final result
        if (tile32.thread_rank() == 0) {
            output[blockIdx.x] = warp_sum;
        }
    }
}

__global__ void multiBlockReduction(float *input, float *output, int n){
    cg::grid_group grid = cg::this_grid();
    cg::thread_block block = cg:: this_thread_block();
    int tid = grid.thread_rank();
    float mySum=0.0f;
    // Each thread processes multiple multiple elements
    for(int i=tid; i< n; i+=gridDim.x*blockDim.x){
        mySum+=input[i];
    }

    // Block level reduction
    mySum = cg::reduce(block,mySum,cg::plus<float>());

    // Grid level reduction 
    if (block.thread_rank()==0){
        mySum =cg::reduce(grid, mySum, cg::plus<float>());
        if (grid.thread_rank()==0){
            output[0] = mySum;
        }   
    }
}

// warp level primitives 
__global__ void warpLevelPrimitives(int* input, int*output, int n){
    int tid = blockIdx.x*blockDim.x+ threadIdx.x;
    int lane = threadIdx.x%32;
    int warp_id = threadIdx.x/32;

    if (tid < n){
        int value = input[tid];

        // warp - level ballot 
        unsigned mask = __ballot_sync(0xffffffff, value>0);

        // warp -level shuffle 
        int shuffled = __shfl_sync(0xffffffff,value,(lane+1)%32);

        // warp - level reduction 
        for (int offset=16 ; offset>0; offset/=2){
            value += __shfl_down_sync(0xffffffff,value, offset);
        }
        output[tid] = value;
    }
}

#include <mma.h>
using namespace nvcuda::wmma;

__global__ void tensorCoreGemm(half *A, half *B, float *C, int M, int N, int K)
{
    // Declare fragments
    fragment<matrix_a, 16, 16, 16, half, row_major> a_frag;
    fragment<matrix_b, 16, 16, 16, half, col_major> b_frag;
    fragment<accumulator, 16, 16, 16, float> c_frag;
    
    // Load fragments
    load_matrix_sync(a_frag, A, K);
    load_matrix_sync(b_frag, B, N);
    
    // Initialize accumulator
    fill_fragment(c_frag, 0.0f);
    
    // Perform matrix multiplication
    mma_sync(c_frag, a_frag, b_frag, c_frag);
    
    // Store result
    store_matrix_sync(C, c_frag, N, mem_row_major);
}

__global__ void unifiedMemoryKernel(float *data, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < n) {
        // Process data directly (prefetch not available in this context)
        data[tid] = sqrt(data[tid]);
    }
}