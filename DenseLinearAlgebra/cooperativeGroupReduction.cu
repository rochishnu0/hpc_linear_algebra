#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>
#include <iostream>
#include <cooperative_groups.h>

using namespace cooperative_groups;

__device__ int reduceSum(thread_group g, int *temp, int val){
    int lane = g.thread_rank();

    // each iteration halves the number of active threads
    // each thread adds its partial sum[i] to sum[lane+i];
    for (int stride = g.size()/2 ; stride >0 ; stride/=2){
        temp[lane]= val;
        g.sync();
        if (lane < stride){
            val+=temp[lane+stride];
        }
    }
    return val;
}

__device__ int thread_sum(int *input, int n){
    int sum=0;
    for (int i=blockIdx.x*blockDim.x+ threadIdx.x; i< n/4; i+=gridDim.x*blockDim.x){
        int4 in = ((int4*)input)[i];
        sum+=in.x+in.y+in.z+in.w;
    }
    return sum;
}

__global__ void sum_kernel_block(int *sum, int *input, int n){
    int my_sum= thread_sum(input,n);

    extern __shared__ int temp[];
    auto g = this_thread_block();

    int block_sum = reduceSum(g, temp, my_sum);

    if (g.thread_rank()==0){
        atomicAdd(sum,block_sum);
    }
}

int main(){
    int n=1<<24;
    int block_size=256;
    int nBlocks = (n+ block_size-1)/block_size;
    int sharedBytes = block_size*sizeof(int);
    int *sum;
    int *data;
    cudaMallocManaged(&sum, sizeof(int));
    cudaMallocManaged(&data, n*sizeof(int));

    std::fill_n(data,n,1);
    cudaMemset(sum,0, sizeof(int));
    sum_kernel_block<<<nBlocks, block_size, sharedBytes>>>(sum, data, n);
    cudaDeviceSynchronize();

    int expected_sum = n;
    std::cout << "Sum: " << *sum << " Expected: " << expected_sum << std::endl;

    cudaFree(sum);
    cudaFree(data);
    return 0;
}