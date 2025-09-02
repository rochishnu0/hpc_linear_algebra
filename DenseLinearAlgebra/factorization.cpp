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

__global__ void transposeInPLace(float* data, int width, int height){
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
