// dist_gemm_rs_validate_hoststaged_fix.cu
// MPI-only (no CUDA-aware MPI), single GPU (device 0).
// Rank 0 builds full A,B (row-major), distributes: A by columns, B by rows.
// Ring reduce-scatter with cuBLASLt (row-major) and CORRECT ldB for submatrix views.
// Rank 0 gathers C blocks, validates vs CPU reference and GPU-full reference.

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cassert>
#include <algorithm>
#include <cmath>
#include <mpi.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#define CHECK_MPI(cmd) do { int e=(cmd); if(e!=MPI_SUCCESS){ \
  fprintf(stderr,"MPI error %d @%s:%d\n",e,__FILE__,__LINE__); MPI_Abort(MPI_COMM_WORLD,e);} } while(0)
#define CHECK_CUDA(cmd) do { cudaError_t e=(cmd); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA error %s @%s:%d\n",cudaGetErrorString(e),__FILE__,__LINE__); MPI_Abort(MPI_COMM_WORLD,1);} } while(0)
#define CHECK_LT(cmd) do { cublasStatus_t s=(cmd); if(s!=CUBLAS_STATUS_SUCCESS){ \
  fprintf(stderr,"cuBLASLt error %d @%s:%d\n",(int)s,__FILE__,__LINE__); MPI_Abort(MPI_COMM_WORLD,1);} } while(0)

static void fill_random(std::vector<float>& h, unsigned seed){
  srand(seed);
  for(auto &x: h) x = float(rand())/RAND_MAX - 0.5f;
}

struct LtCtx {
  cublasLtHandle_t lt;
  void* workspace{nullptr};
  size_t ws_bytes{1<<24}; // 16MB
  LtCtx(){ CHECK_LT(cublasLtCreate(&lt)); CHECK_CUDA(cudaMalloc(&workspace, ws_bytes)); }
  ~LtCtx(){ if(workspace) cudaFree(workspace); cublasLtDestroy(lt); }
};

// Row-major GEMM with explicit leading dimensions:
// A: (m×k) row-major with ldA,  B: (k×n) row-major with ldB,
// C: (m×n) row-major with ldC; D is same shape with ldD.
// Computes D = A*B + beta*C.
static void lt_matmul_rowmajor_accum_ld(
    LtCtx& ctx, int m, int k, int n,
    const float* dA, int ldA,
    const float* dB, int ldB,
    float* dC, int ldC,
    float* dD, int ldD,
    float beta, cudaStream_t stream=0)
{
  const float alpha = 1.0f;
  cublasComputeType_t compute = CUBLAS_COMPUTE_32F;
  cudaDataType_t dtype = CUDA_R_32F;

  cublasLtMatmulDesc_t op; CHECK_LT(cublasLtMatmulDescCreate(&op, compute, dtype));
  cublasOperation_t tn = CUBLAS_OP_N;
  CHECK_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tn, sizeof(tn)));
  CHECK_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tn, sizeof(tn)));

  cublasLtMatrixLayout_t Ad,Bd,Cd,Dd;
  CHECK_LT(cublasLtMatrixLayoutCreate(&Ad, dtype, m, k, ldA));
  CHECK_LT(cublasLtMatrixLayoutCreate(&Bd, dtype, k, n, ldB));
  CHECK_LT(cublasLtMatrixLayoutCreate(&Cd, dtype, m, n, ldC));
  CHECK_LT(cublasLtMatrixLayoutCreate(&Dd, dtype, m, n, ldD));
  cublasLtOrder_t row = CUBLASLT_ORDER_ROW;
  CHECK_LT(cublasLtMatrixLayoutSetAttribute(Ad, CUBLASLT_MATRIX_LAYOUT_ORDER, &row, sizeof(row)));
  CHECK_LT(cublasLtMatrixLayoutSetAttribute(Bd, CUBLASLT_MATRIX_LAYOUT_ORDER, &row, sizeof(row)));
  CHECK_LT(cublasLtMatrixLayoutSetAttribute(Cd, CUBLASLT_MATRIX_LAYOUT_ORDER, &row, sizeof(row)));
  CHECK_LT(cublasLtMatrixLayoutSetAttribute(Dd, CUBLASLT_MATRIX_LAYOUT_ORDER, &row, sizeof(row)));

  cublasLtMatmulPreference_t pref; CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
  CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &ctx.ws_bytes, sizeof(ctx.ws_bytes)));

  cublasLtMatmulHeuristicResult_t heur; int ret=0;
  CHECK_LT(cublasLtMatmulAlgoGetHeuristic(ctx.lt, op, Ad, Bd, Cd, Dd, pref, 1, &heur, &ret));
  if(ret==0){ fprintf(stderr,"No heuristic for m=%d k=%d n=%d\n",m,k,n); MPI_Abort(MPI_COMM_WORLD,1); }

  CHECK_LT(cublasLtMatmul(ctx.lt, op, &alpha,
                          dA, Ad, dB, Bd, &beta,
                          dC, Cd, dD, Dd,
                          &heur.algo, ctx.workspace, ctx.ws_bytes, stream));

  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd);
  cublasLtMatrixLayoutDestroy(Cd); cublasLtMatrixLayoutDestroy(Dd);
  cublasLtMatmulDescDestroy(op);
}

// Pack A[:, col0:col1] (row-major M×K) into contiguous row-major M×Ki
static void pack_A_colblock(const std::vector<float>& A, int M, int K, int col0, int col1,
                            std::vector<float>& Ablk)
{
  const int Ki = col1 - col0; Ablk.resize((size_t)M*Ki);
  for(int r=0;r<M;++r){
    const float* src = &A[(size_t)r*K + col0];
    float* dst = &Ablk[(size_t)r*Ki];
    std::copy(src, src+Ki, dst);
  }
}

// CPU row-major C = A*B
static void cpu_gemm(const std::vector<float>& A, const std::vector<float>& B,
                     std::vector<float>& C, int M, int K, int N)
{
  C.assign((size_t)M*N, 0.0f);
  for(int i=0;i<M;++i){
    for(int k=0;k<K;++k){
      float aik = A[(size_t)i*K + k];
      const float* Bk = &B[(size_t)k*N];
      float* Ci = &C[(size_t)i*N];
      for(int j=0;j<N;++j) Ci[j] += aik * Bk[j];
    }
  }
}

// Reassemble [C0|C1|...|C_{P-1}] (each M×Nj) into row-major M×N
static void reassemble_C_from_colblocks(const std::vector<float>& blocks, int M, int N, int P, std::vector<float>& C){
  const int Nj = N/P;
  C.assign((size_t)M*N, 0.0f);
  for(int r=0;r<M;++r){
    for(int j=0;j<P;++j){
      const float* src = &blocks[(size_t)j*M*Nj + (size_t)r*Nj];
      float* dst = &C[(size_t)r*N + (size_t)j*Nj];
      std::copy(src, src+Nj, dst);
    }
  }
}

int main(int argc, char** argv){
  CHECK_MPI(MPI_Init(&argc,&argv));
  int P, rank; CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD,&P)); CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD,&rank));
  if(P<2){ if(rank==0) fprintf(stderr,"Run with at least 2 ranks.\n"); MPI_Abort(MPI_COMM_WORLD,1); }

  // Problem sizes
  int M = (argc>1)?atoi(argv[1]):1024;
  int K = (argc>2)?atoi(argv[2]):1024;
  int N = (argc>3)?atoi(argv[3]):1024;
  if(K%P || N%P){ if(rank==0) fprintf(stderr,"Require K and N divisible by P=%d.\n",P); MPI_Abort(MPI_COMM_WORLD,1); }
  const int Ki = K/P;
  const int Nj = N/P;

  // Single GPU
  CHECK_CUDA(cudaSetDevice(0));
  LtCtx lt;

  // Host receive buffers for this rank
  std::vector<float> hA_local((size_t)M*Ki);
  std::vector<float> hBrow_local((size_t)Ki*N);

  // Rank 0 constructs and distributes
  std::vector<float> hA_full, hB_full;
  if(rank==0){
    hA_full.resize((size_t)M*K);
    hB_full.resize((size_t)K*N);
    fill_random(hA_full, 42u);
    fill_random(hB_full, 24u);

    for(int r=0;r<P;++r){
      std::vector<float> Ablk; pack_A_colblock(hA_full,M,K,r*Ki,(r+1)*Ki,Ablk);
      const float* Brow = &hB_full[(size_t)r*Ki*N];
      if(r==0){
        std::copy(Ablk.begin(),Ablk.end(),hA_local.begin());
        std::copy(Brow,Brow+(size_t)Ki*N,hBrow_local.begin());
      }else{
        CHECK_MPI(MPI_Send(Ablk.data(), (int)Ablk.size(), MPI_FLOAT, r, 100, MPI_COMM_WORLD));
        CHECK_MPI(MPI_Send(Brow, (int)(Ki*(size_t)N), MPI_FLOAT, r, 200, MPI_COMM_WORLD));
      }
    }
  }else{
    CHECK_MPI(MPI_Recv(hA_local.data(), (int)(M*(size_t)Ki), MPI_FLOAT, 0, 100, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
    CHECK_MPI(MPI_Recv(hBrow_local.data(), (int)(Ki*(size_t)N), MPI_FLOAT, 0, 200, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
  }

  // Device allocations
  float *dA=nullptr, *dBrow=nullptr, *dY=nullptr, *dC_local=nullptr;
  CHECK_CUDA(cudaMalloc(&dA,    sizeof(float)*M*(size_t)Ki));
  CHECK_CUDA(cudaMalloc(&dBrow, sizeof(float)*Ki*(size_t)N));
  CHECK_CUDA(cudaMalloc(&dY,    sizeof(float)*M*(size_t)Nj));
  CHECK_CUDA(cudaMalloc(&dC_local, sizeof(float)*M*(size_t)Nj));
  CHECK_CUDA(cudaMemcpy(dA,    hA_local.data(),    sizeof(float)*M*(size_t)Ki, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dBrow, hBrow_local.data(), sizeof(float)*Ki*(size_t)N, cudaMemcpyHostToDevice));

  // Host-STAGED ring buffers (pinned)
  float *hY_send=nullptr, *hY_recv=nullptr;
  CHECK_CUDA(cudaHostAlloc(&hY_send, sizeof(float)*M*(size_t)Nj, cudaHostAllocPortable));
  CHECK_CUDA(cudaHostAlloc(&hY_recv, sizeof(float)*M*(size_t)Nj, cudaHostAllocPortable));

  const int TAG_BASE = 7000;
  const int prev = (rank-1+P)%P;
  const int next = (rank+1)%P;

  // Ring reduce-scatter per output block j
  for(int j=0;j<P;++j){
    const int s = (j+1)%P;

    // Submatrix view B_ij: pointer offset to column-block j, BUT ldB must be parent N
    const float* dBij = dBrow + (size_t)j*Nj;  // base of column block j (row-major)
    const int ldB_parent = N;                  // <-- CRITICAL FIX

    if(rank==s){
      // dY = Ai*Bij
      lt_matmul_rowmajor_accum_ld(lt, M, Ki, Nj,
                                  dA, /*ldA=*/Ki,
                                  dBij, /*ldB=*/ldB_parent,
                                  /*C=*/dY, /*ldC=*/Nj,
                                  /*D=*/dY, /*ldD=*/Nj,
                                  /*beta=*/0.0f);
      CHECK_CUDA(cudaMemcpy(hY_send, dY, sizeof(float)*M*(size_t)Nj, cudaMemcpyDeviceToHost));
      CHECK_MPI(MPI_Send(hY_send, M*Nj, MPI_FLOAT, next, TAG_BASE+j, MPI_COMM_WORLD));
    }else{
      CHECK_MPI(MPI_Recv(hY_recv, M*Nj, MPI_FLOAT, prev, TAG_BASE+j, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
      CHECK_CUDA(cudaMemcpy(dY, hY_recv, sizeof(float)*M*(size_t)Nj, cudaMemcpyHostToDevice));
      // dY = Ai*Bij + dY
      lt_matmul_rowmajor_accum_ld(lt, M, Ki, Nj,
                                  dA, /*ldA=*/Ki,
                                  dBij, /*ldB=*/ldB_parent,
                                  /*C=*/dY, /*ldC=*/Nj,
                                  /*D=*/dY, /*ldD=*/Nj,
                                  /*beta=*/1.0f);
      if(rank!=j){
        CHECK_CUDA(cudaMemcpy(hY_send, dY, sizeof(float)*M*(size_t)Nj, cudaMemcpyDeviceToHost));
        CHECK_MPI(MPI_Send(hY_send, M*Nj, MPI_FLOAT, next, TAG_BASE+j, MPI_COMM_WORLD));
      }else{
        CHECK_CUDA(cudaMemcpyAsync(dC_local, dY, sizeof(float)*M*(size_t)Nj, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
      }
    }
  }

  // Gather C blocks to rank 0
  std::vector<float> hC_local((size_t)M*Nj);
  CHECK_CUDA(cudaMemcpy(hC_local.data(), dC_local, sizeof(float)*M*(size_t)Nj, cudaMemcpyDeviceToHost));
  std::vector<float> hC_blocks;
  if(rank==0) hC_blocks.resize((size_t)P*M*Nj);
  CHECK_MPI(MPI_Gather(hC_local.data(), (int)(M*(size_t)Nj), MPI_FLOAT,
                       rank==0? hC_blocks.data():nullptr, (int)(M*(size_t)Nj), MPI_FLOAT,
                       0, MPI_COMM_WORLD));

  if(rank==0){
    // CPU reference
    std::vector<float> hC_cpu;
    cpu_gemm(hA_full, hB_full, hC_cpu, M, K, N);

    // GPU full reference (optional, also row-major)
    float *dA_full=nullptr, *dB_full=nullptr, *dC_full=nullptr;
    CHECK_CUDA(cudaMalloc(&dA_full, sizeof(float)*(size_t)M*K));
    CHECK_CUDA(cudaMalloc(&dB_full, sizeof(float)*(size_t)K*N));
    CHECK_CUDA(cudaMalloc(&dC_full, sizeof(float)*(size_t)M*N));
    CHECK_CUDA(cudaMemcpy(dA_full, hA_full.data(), sizeof(float)*(size_t)M*K, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB_full, hB_full.data(), sizeof(float)*(size_t)K*N, cudaMemcpyHostToDevice));

    lt_matmul_rowmajor_accum_ld(lt, M, K, N,
                                dA_full, /*ldA=*/K,
                                dB_full, /*ldB=*/N,
                                /*C=*/dC_full, /*ldC=*/N,
                                /*D=*/dC_full, /*ldD=*/N,
                                /*beta=*/0.0f);

    std::vector<float> hC_full((size_t)M*N);
    CHECK_CUDA(cudaMemcpy(hC_full.data(), dC_full, sizeof(float)*(size_t)M*N, cudaMemcpyDeviceToHost));

    std::vector<float> hC_dist; reassemble_C_from_colblocks(hC_blocks, M, N, P, hC_dist);

    // Validate vs CPU reference
    double linf_cpu=0.0, num_cpu=0.0, den_cpu=0.0;
    for(size_t i=0;i<(size_t)M*N;++i){
      double d = (double)hC_dist[i] - (double)hC_cpu[i];
      linf_cpu = std::max(linf_cpu, std::abs(d));
      num_cpu += d*d; den_cpu += (double)hC_cpu[i]*(double)hC_cpu[i];
    }
    double relF_cpu = std::sqrt(num_cpu / std::max(den_cpu,1e-30));

    // Validate vs GPU full reference
    double linf_gpu=0.0, num_gpu=0.0, den_gpu=0.0;
    for(size_t i=0;i<(size_t)M*N;++i){
      double d = (double)hC_dist[i] - (double)hC_full[i];
      linf_gpu = std::max(linf_gpu, std::abs(d));
      num_gpu += d*d; den_gpu += (double)hC_full[i]*(double)hC_full[i];
    }
    double relF_gpu = std::sqrt(num_gpu / std::max(den_gpu,1e-30));

    printf("Validation:\n");
    printf("  vs CPU: ||C_dist - C_cpu||_inf = %.6e, relF = %.6e\n", linf_cpu, relF_cpu);
    printf("  vs GPU: ||C_dist - C_gpu||_inf = %.6e, relF = %.6e\n", linf_gpu, relF_gpu);

    cudaFree(dA_full); cudaFree(dB_full); cudaFree(dC_full);
  }

  // Cleanup
  if(hY_send) cudaFreeHost(hY_send);
  if(hY_recv) cudaFreeHost(hY_recv);
  cudaFree(dA); cudaFree(dBrow); cudaFree(dY); cudaFree(dC_local);
  CHECK_MPI(MPI_Barrier(MPI_COMM_WORLD));
  CHECK_MPI(MPI_Finalize());
  return 0;
}
