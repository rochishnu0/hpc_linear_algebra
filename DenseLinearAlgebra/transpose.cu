#include <iostream>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define TILE_DIM 32 
#define BLOCK_ROWS 8


__global__ void transposeInPlace(float* data, int width, int height);

void launchTransposeInPlaceKernel(float* d_data, int width, int height){
    dim3 block(TILE_DIM, BLOCK_ROWS);
    int max_dim = std::max(width, height);
    int num_tiles = (max_dim + TILE_DIM - 1) / TILE_DIM;
    dim3 grid(num_tiles, num_tiles);
    transposeInPlace<<<grid, block>>>(d_data, width, height);
}

__global__ void transposeInPlace(float* data, int width, int height){
    __shared__ float tileA[TILE_DIM][TILE_DIM+1];
    __shared__ float tileB[TILE_DIM][TILE_DIM+1];

    int bx = blockIdx.x;
    int by = blockIdx.y;

    if (by < bx) return; // not processing any tiles above the diagonal separately 

    bool is_diagonal = (bx==by);
    if (is_diagonal){
        for (int j=0; j < TILE_DIM; j += BLOCK_ROWS){
            // load tile (bx,by)

            int row = bx *TILE_DIM + j + threadIdx.y;
            int col = by *TILE_DIM + threadIdx.x;
            if (row < height && col < width){
                tileA[threadIdx.y + j][threadIdx.x]= data[row*width + col];
            }
        }
    }else{
        for (int j=0; j < TILE_DIM; j+= BLOCK_ROWS){
            // load tile (bx,by)
            int row = bx * TILE_DIM + j + threadIdx.y;
            int col = by * TILE_DIM + threadIdx.x;
            if (row < height && col < width){
                tileA[threadIdx.y + j][threadIdx.x] = data[row * width + col];
            }
        }
        for (int j=0; j < TILE_DIM; j += BLOCK_ROWS){   
            // load tile (by,bx)
            int row = by * TILE_DIM + j + threadIdx.y;
            int col = bx * TILE_DIM + threadIdx.x;
            if (row < height && col < width){
                tileB[threadIdx.y + j][threadIdx.x] = data[row * width + col];
            }
        }
    }
    __syncthreads();
    if (is_diagonal){
    // write to (bx,by)
        for (int j=0; j < TILE_DIM; j+=BLOCK_ROWS){
            int row = bx * TILE_DIM +j + threadIdx.y;
            int col = by * TILE_DIM + threadIdx.x;
            if (row < width && col < height){
                data[row*height+ col] = tileA[threadIdx.x][threadIdx.y+j];
            }
        }
    }else{
        //write to (bx,by)
        for (int j=0; j < TILE_DIM; j+=BLOCK_ROWS){
            int row = bx * TILE_DIM +j + threadIdx.y;
            int col = by * TILE_DIM + threadIdx.x;
            if (row < width && col < height){
                data[row*height+ col] = tileA[threadIdx.x][threadIdx.y+j];
            }
        }
        // write to (by,bx)
        for (int j=0; j < TILE_DIM; j+=BLOCK_ROWS){
            int row = by * TILE_DIM +j + threadIdx.y;
            int col = bx * TILE_DIM + threadIdx.x;
            if (row < width && col < height){
                data[row*height+ col] = tileB[threadIdx.x][threadIdx.y+j];
            }
        }
    }
}
// write main function to test it 

int main() {
    const int width = 8;
    const int height = 6;
    std::vector<float> h_matrix(width * height);
    // Initialize matrix with row-major order
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            h_matrix[i * width + j] = i * width + j + 1;
        }
    }
    std::cout << "Original matrix (row-major):\n";
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            std::cout << h_matrix[i * width + j] << " ";
        }
        std::cout << "\n";
    }

    float* d_matrix;
    cudaMalloc(&d_matrix, width * height * sizeof(float));
    cudaMemcpy(d_matrix, h_matrix.data(), width * height * sizeof(float), cudaMemcpyHostToDevice);

    launchTransposeInPlaceKernel(d_matrix, width, height);
    cudaDeviceSynchronize();

    std::vector<float> h_transposed(width * height);
    cudaMemcpy(h_transposed.data(), d_matrix, width * height * sizeof(float), cudaMemcpyDeviceToHost);

    std::cout << "\nTransposed matrix (should be col-major):\n";
    for (int i = 0; i < width; ++i) {
        for (int j = 0; j < height; ++j) {
            std::cout << h_transposed[i * height + j] << " ";
        }
        std::cout << "\n";
    }

    cudaFree(d_matrix);
    return 0;
} 
