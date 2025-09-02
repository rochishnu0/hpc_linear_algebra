#pragma once

#include <algorithm>
#include <cassert>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda/barrier>
#include <cuda_runtime.h>

#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))
#define WARPSIZE 32

namespace {
template <const int BM, const int BK, const int rowStrideA, typename T>
__device__ void loadFromGmem(int N, float *A, float *x, float *As, float *xs,
                             int innerRowA, int innerColA, int innerIdxX, T &barrier) {

  // Load matrix A tiles into shared memory
  for (uint offset = 0; offset + rowStrideA <= BM; offset += rowStrideA) {
    cuda::memcpy_async(&As[(innerColA * 4 + 0) * BM + innerRowA + offset],
                       &A[(innerRowA + offset) * N + innerColA * 4],
                       cuda::aligned_size_t<sizeof(float)>(sizeof(float)),
                       barrier);
    cuda::memcpy_async(&As[(innerColA * 4 + 1) * BM + innerRowA + offset],
                       &A[(innerRowA + offset) * N + innerColA * 4 + 1],
                       cuda::aligned_size_t<sizeof(float)>(sizeof(float)),
                       barrier);
    cuda::memcpy_async(&As[(innerColA * 4 + 2) * BM + innerRowA + offset],
                       &A[(innerRowA + offset) * N + innerColA * 4 + 2],
                       cuda::aligned_size_t<sizeof(float)>(sizeof(float)),
                       barrier);
    cuda::memcpy_async(&As[(innerColA * 4 + 3) * BM + innerRowA + offset],
                       &A[(innerRowA + offset) * N + innerColA * 4 + 3],
                       cuda::aligned_size_t<sizeof(float)>(sizeof(float)),
                       barrier);
  }

  // Load vector x tiles into shared memory
  for (uint offset = 0; offset + 4 <= BK; offset += 4) {
    cuda::memcpy_async(&xs[innerIdxX * 4 + offset],
                       &x[innerIdxX * 4 + offset],
                       cuda::aligned_size_t<sizeof(float4)>(sizeof(float4)),
                       barrier);
  }
}

template <const int BM, const int BK, const int WM, const int WMITER, 
          const int WSUBM, const int TM>
__device__ void
processFromSmem(float *regM, float *regX, float *threadResults, const float *As,
                const float *xs, const uint warpRow, const uint threadRowInWarp) {
  for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
    // populate registers for whole warptile
    for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx) {
      for (uint i = 0; i < TM; ++i) {
        regM[wSubRowIdx * TM + i] =
            As[(dotIdx * BM) + warpRow * WM + wSubRowIdx * WSUBM +
               threadRowInWarp * TM + i];
      }
    }
    
    // Load vector x element
    regX[0] = xs[dotIdx];

    // execute warptile matvec
    for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx) {
      // calculate per-thread results
      for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
        threadResults[wSubRowIdx * TM + resIdxM] +=
            regM[wSubRowIdx * TM + resIdxM] * regX[0];
      }
    }
  }
}

} // namespace

/*
 * @tparam BM The threadblock size for M dimension SMEM caching.
 * @tparam BK The threadblock size for K dimension SMEM caching.
 * @tparam WM M dim of continuous tile computed by each warp
 * @tparam WMITER The number of subwarp tiling steps in M dimension.
 * @tparam TM The per-thread tile size for M dimension.
 */
template <const int BM, const int BK, const int WM, const int WMITER, 
          const int TM, const int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS)
    runSgemvDoubleBuffering(int M, int N, float alpha, float *A, float *x,
                           float beta, float *y) {
  auto block = cooperative_groups::this_thread_block();
  __shared__ cuda::barrier<cuda::thread_scope::thread_scope_block> frontBarrier;
  __shared__ cuda::barrier<cuda::thread_scope::thread_scope_block> backBarrier;
  auto frontBarrierPtr = &frontBarrier;
  auto backBarrierPtr = &backBarrier;
  if (block.thread_rank() == 0) {
    init(&frontBarrier, block.size());
    init(&backBarrier, block.size());
  }
  __syncthreads();

  const uint cRow = blockIdx.x;

  // Placement of the warp in the threadblock tile
  const uint warpIdx = threadIdx.x / WARPSIZE; // the warp this thread is in
  const uint warpRow = warpIdx;

  // size of the warp subtile
  constexpr uint WSUBM = WM / WMITER; // 64/2=32

  // Placement of the thread in the warp subtile
  const uint threadIdxInWarp = threadIdx.x % WARPSIZE;         // [0, 31]
  const uint threadRowInWarp = threadIdxInWarp % (WSUBM / TM); // i%(32/4)

  // allocate space for the current blocktile in SMEM
  __shared__ float As[2 * BM * BK];
  __shared__ float xs[2 * BK];

  // Move blocktile to beginning of A's row and x's column
  A += cRow * BM * N;
  x += 0; // x starts from beginning
  // Move y_ptr to warp's output tile
  y += cRow * BM + warpRow * WM;

  // calculating the indices that this thread will load into SMEM
  // we'll load 128bit / 32bit = 4 elements per thread at each step
  const uint innerRowA = threadIdx.x / (BK / 4);
  const uint innerColA = threadIdx.x % (BK / 4);
  constexpr uint rowStrideA = (NUM_THREADS * 4) / BK;
  const uint innerIdxX = threadIdx.x;

  // allocate thread-local cache for results in registerfile
  float threadResults[WMITER * TM] = {0.0};
  // we cache into registers on the warptile level
  float regM[WMITER * TM] = {0.0};
  float regX[1] = {0.0};

  int As_offset = 0;
  int xs_offset = 0;

  // double-buffering: load first blocktile into SMEM
  loadFromGmem<BM, BK, rowStrideA>(
      N, A, x, As + As_offset * BM * BK, xs + xs_offset * BK, innerRowA,
      innerColA, innerIdxX, (*frontBarrierPtr));

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < N - BK; bkIdx += BK) {
    // double-buffering: load next blocktile into SMEM
    loadFromGmem<BM, BK, rowStrideA>(
        N, A + BK, x + BK, As + (1 - As_offset) * BM * BK,
        xs + (1 - xs_offset) * BK, innerRowA, innerColA, innerIdxX,
        (*backBarrierPtr));

    // compute the current blocktile
    (*frontBarrierPtr).arrive_and_wait();
    processFromSmem<BM, BK, WM, WMITER, WSUBM, TM>(
        regM, regX, threadResults, As + As_offset * BM * BK,
        xs + xs_offset * BK, warpRow, threadRowInWarp);
    A += BK;     // move BK columns to right
    x += BK;     // move BK elements to right

    As_offset = 1 - As_offset;
    xs_offset = 1 - xs_offset;
    // swap the front and back barriers
    auto tmp = frontBarrierPtr;
    frontBarrierPtr = backBarrierPtr;
    backBarrierPtr = tmp;

    __syncthreads();
  }

  // compute the last blocktile
  (*frontBarrierPtr).arrive_and_wait();
  processFromSmem<BM, BK, WM, WMITER, WSUBM, TM>(
      regM, regX, threadResults, As + As_offset * BM * BK,
      xs + xs_offset * BK, warpRow, threadRowInWarp);

  // write out the results
  for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx) {
    // move y pointer to current warp subtile
    float *y_interim = y + wSubRowIdx * WSUBM;
    for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
      // load y element into register
      float tmp = y_interim[threadRowInWarp * TM + resIdxM];
      // perform GEMV update in reg
      const int i = wSubRowIdx * TM + resIdxM;
      tmp = alpha * threadResults[i] + beta * tmp;
      // write back
      y_interim[threadRowInWarp * TM + resIdxM] = tmp;
    }
  }
} 