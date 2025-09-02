#include <cuda_runtime.h>
#include <stdio.h>
#include <vector>
#include <iostream>
__global__ void reverseArray(int* input, size_t N){
    size_t id = blockIdx.x*blockDim.x + threadIdx.x;
    if (id< N/2){
        int temp = input[id];
        input[id] = input[N-1-id];
        input[N-1-id] = temp;
    }
}

__global__ void reverseArrayOpt(int* input, size_t N){
    const int VEC_SIZE=4;
    int idx = blockIdx.x*blockDim.x+ threadIdx.x;

    size_t p =idx* VEC_SIZE;
    size_t num_elem= min(static_cast<size_t>(VEC_SIZE), N/2-p);

    size_t high_pos = N-p-num_elem;

    if(p>=N/2) return;

    if (num_elem==VEC_SIZE){
        int4 low_vec = reinterpret_cast<int4*>(input+p)[0];
        int4 high_vec = reinterpret_cast<int4*>(input+high_pos)[0];

        int4 new_low;
        new_low.x = high_vec.w;
        new_low.y = high_vec.z;
        new_low.z = high_vec.y;
        new_low.w = high_vec.x;

        int4 new_high;
        new_high.x = low_vec.w;
        new_high.y = low_vec.z;
        new_high.z = low_vec.y;
        new_high.w = low_vec.x;

        reinterpret_cast<int4*>(input+p)[0] = new_low;
        reinterpret_cast<int4*>(input+high_pos)[0] = new_high;
    }else{
        for (int i=0; i< num_elem;i++){
            int temp = input[p+i];
            input[p+i] = input[high_pos+i];
            input[high_pos+i]=temp;    
        }
    }
}
int main(){
    size_t N= 1<<30;
    std::vector<int> h_input(N);
    for (int i=0; i< N; i++){
        h_input[i]=i;
    }
    int *d_input= nullptr;
    cudaMalloc(&d_input, N*sizeof(int));
    cudaMemcpy(d_input, h_input.data(), N*sizeof(int),cudaMemcpyHostToDevice);
    int block_size = 256;
    int grid_size = (N+ block_size-1)/block_size;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);cudaEventCreate(&stop);
    cudaEventRecord(start);
    reverseArray<<<grid_size, block_size>>>(d_input, N);
    cudaEventRecord(stop);
    cudaDeviceSynchronize();
    float milliseconds=0.0f;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout<<"Time taken: " << milliseconds << "ms" << std::endl;
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaMemcpy(h_input.data(), d_input, N*sizeof(int), cudaMemcpyDeviceToHost);
    for (int i=0; i< 10; i++){
        std::cout<<h_input[i] << std::endl;
    }
    cudaFree(d_input);
    return 0;
}
