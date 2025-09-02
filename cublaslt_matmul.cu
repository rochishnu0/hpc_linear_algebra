// rowmajor_cublasLt_gemm.cu
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdio>
#include <vector>
#include <cmath>
#include <cstdlib>

#define CHECK_CUDA(call) do { \
  cudaError_t err = (call); \
  if (err != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
    std::exit(EXIT_FAILURE); \
  } \
} while(0)

#define CHECK_CUBLAS(call) do { \
  cublasStatus_t s = (call); \
  if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS/cuBLASLt error %d at %s:%d\n", int(s), __FILE__, __LINE__); \
    std::exit(EXIT_FAILURE); \
  } \
} while(0)

static void cpu_gemm_row_major(int M, int N, int K,
                               const float* A, const float* B, float* C)
{
  // C[MxN] = A[MxK] * B[KxN], all row-major
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        acc += (double)A[i*K + k] * (double)B[k*N + j];
      }
      C[i*N + j] = (float)acc;
    }
  }
}

int main() {
  // Problem size (feel free to change)
  const int M = 128, N = 256, K = 64;

  // Host buffers (row-major)
  std::vector<float> hA(M*K), hB(K*N), hC(M*N, 0.0f), hRef(M*N, 0.0f);

  // Initialize inputs with simple pattern
  for (int i = 0; i < M; ++i)
    for (int k = 0; k < K; ++k)
      hA[i*K + k] = 0.01f * (i + k + 1);

  for (int k = 0; k < K; ++k)
    for (int j = 0; j < N; ++j)
      hB[k*N + j] = 0.02f * (k + j + 1);

  // CPU reference (row-major)
  cpu_gemm_row_major(M, N, K, hA.data(), hB.data(), hRef.data());

  // Device buffers
  float *dA = nullptr, *dB = nullptr, *dC = nullptr;
  CHECK_CUDA(cudaMalloc(&dA, sizeof(float)*M*K));
  CHECK_CUDA(cudaMalloc(&dB, sizeof(float)*K*N));
  CHECK_CUDA(cudaMalloc(&dC, sizeof(float)*M*N));
  CHECK_CUDA(cudaMemcpy(dA, hA.data(), sizeof(float)*M*K, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dB, hB.data(), sizeof(float)*K*N, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(dC, 0, sizeof(float)*M*N));

  // cuBLASLt handle
  cublasLtHandle_t lt;
  CHECK_CUBLAS(cublasLtCreate(&lt));

  // ----- Create descriptors -----
  // Operation descriptor: compute in FP32, scale type FP32, no transposes
  cublasLtMatmulDesc_t opDesc;
  CHECK_CUBLAS(cublasLtMatmulDescCreate(&opDesc,
                                        CUBLAS_COMPUTE_32F,  // compute type
                                        CUDA_R_32F));        // scale type

  cublasOperation_t trans = CUBLAS_OP_N;
  CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
      opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
  CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
      opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &trans, sizeof(trans)));

  // Matrix layouts (explicitly row-major via ORDER attribute)
  // For row-major, leading dimension = number of columns
  const int lda = K;
  const int ldb = N;
  const int ldc = N;

  cublasLtMatrixLayout_t Adesc, Bdesc, Cdesc;
  CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_32F, M, K, lda));
  CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_32F, K, N, ldb));
  CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_32F, M, N, ldc));

  // Set row-major order on each layout
  cublasLtOrder_t rowOrder = CUBLASLT_ORDER_ROW;
  CHECK_CUBLAS(cublasLtMatrixLayoutSetAttribute(
      Adesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &rowOrder, sizeof(rowOrder)));
  CHECK_CUBLAS(cublasLtMatrixLayoutSetAttribute(
      Bdesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &rowOrder, sizeof(rowOrder)));
  CHECK_CUBLAS(cublasLtMatrixLayoutSetAttribute(
      Cdesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &rowOrder, sizeof(rowOrder)));

  // -----

  // ----- Find best algorithm -----
  cublasLtMatmulHeuristicResult_t heuristicResult;
  cublasLtMatmulPreference_t preference;
  CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&preference));
  
  // Set workspace size preference
  size_t workspaceSize = 0;
  CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(
      preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspaceSize, sizeof(workspaceSize)));

  // Find best algorithm
  int returnedResults = 0;
  CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(
      lt, opDesc, Adesc, Bdesc, Cdesc, Cdesc, preference, 1, &heuristicResult, &returnedResults));

  if (returnedResults == 0) {
    fprintf(stderr, "No algorithm found!\n");
    std::exit(EXIT_FAILURE);
  }

  // ----- Perform matrix multiplication -----
  const float alpha = 1.0f, beta = 0.0f;
  void* workspace = nullptr;
  size_t matmulWorkspaceSize = 0;
  CHECK_CUBLAS(cublasLtMatmul(lt, opDesc, &alpha, dA, Adesc, dB, Bdesc, &beta, dC, Cdesc, dC, Cdesc, &heuristicResult.algo, workspace, matmulWorkspaceSize, 0));

  // ----- Copy result back to host -----
  CHECK_CUDA(cudaMemcpy(hC.data(), dC, sizeof(float)*M*N, cudaMemcpyDeviceToHost));

  // ----- Verify result -----
  float maxError = 0.0f;
  for (int i = 0; i < M*N; ++i) {
    float error = std::abs(hC[i] - hRef[i]);
    if (error > maxError) maxError = error;
  }

  printf("Matrix multiplication completed!\n");
  printf("Problem size: M=%d, N=%d, K=%d\n", M, N, K);
  printf("Max absolute error: %e\n", maxError);
  printf("Result verification: %s\n", maxError < 1e-3f ? "PASSED" : "FAILED");

  // ----- Cleanup -----
  CHECK_CUBLAS(cublasLtMatmulPreferenceDestroy(preference));
  CHECK_CUBLAS(cublasLtMatmulDescDestroy(opDesc));
  CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(Adesc));
  CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(Bdesc));
  CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(Cdesc));
  CHECK_CUBLAS(cublasLtDestroy(lt));

  CHECK_CUDA(cudaFree(dA));
  CHECK_CUDA(cudaFree(dB));
  CHECK_CUDA(cudaFree(dC));

  printf("Cleanup completed successfully.\n");
  return 0;
}



