#include <iostream>
#include <vector>
#include <queue>
#include <omp.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <random>
#include <chrono>
#include <uuid/uuid.h>

// Constants
const int CUTOFF_SIZE = 512; // Adjust based on GPU memory
const int NUM_STREAMS_PER_GPU = 4; // Number of streams per GPU
const int NUM_GPUS = 1; // Adjust based on available GPUs
const int NUM_THREADS = 8; // Number of CPU threads

// Error checking macro for CUDA
#define CUDA_CHECK(err) do { \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " at line " << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
} while(0)

// Error checking macro for CUBLAS
#define CUBLAS_CHECK(err) do { \
    if (err != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "CUBLAS Error: " << err << " at line " << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
} while(0)

// Matrix structure
struct Matrix {
    double* data;
    int rows, cols;
    Matrix(int r, int c) : rows(r), cols(c) {
        data = new double[r * c];
        std::fill(data, data + r * c, 0.0f);
    }
    ~Matrix() { delete[] data; }
};

// Task structure for C_ij
struct Task {
    int i, j; // Indices for C_ij
    Matrix* A, *B, *C; // Input and output matrices
    int blockSize;
};

// Function to allocate device memory
double* allocateDeviceMemory(int size) {
    double* d_ptr;
    CUDA_CHECK(cudaMalloc(&d_ptr, size * sizeof(double)));
    return d_ptr;
}

// Function to perform classical matrix multiplication on GPU using CUBLAS
void classicalMatrixMul(cublasHandle_t handle, double* d_A, double* d_B, double* d_C, int n, int k, int m, cudaStream_t stream) {
    const double alpha = 1.0, beta = 0.0;
    CUBLAS_CHECK(cublasSetStream(handle, stream));
    CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, d_B, m, d_A, k, &beta, d_C, m));
}

// Function to perform matrix addition on CPU
void matrixAdd(double* A, double* B, double* result, int rows, int cols, bool subtract = false) {
    #pragma omp parallel for collapse(2) num_threads(NUM_THREADS)
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int idx = i * cols + j;
            result[idx] = subtract ? A[idx] - B[idx] : A[idx] + B[idx];
        }
    }
}

// Heterogeneous Strassen algorithm for a single block
void strassenBlock(Matrix* A, Matrix* B, Matrix* C, int blockSize, cublasHandle_t handle, cudaStream_t stream) {
    if (blockSize <= CUTOFF_SIZE) {
        // Perform classical matrix multiplication on GPU
        double *d_A, *d_B, *d_C;
        d_A = allocateDeviceMemory(A->rows * A->cols);
        d_B = allocateDeviceMemory(B->rows * B->cols);
        d_C = allocateDeviceMemory(C->rows * C->cols);

        CUDA_CHECK(cudaMemcpyAsync(d_A, A->data, A->rows * A->cols * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_B, B->data, B->rows * B->cols * sizeof(double), cudaMemcpyHostToDevice, stream));
        classicalMatrixMul(handle, d_A, d_B, d_C, A->rows, A->cols, B->cols, stream);
        CUDA_CHECK(cudaMemcpyAsync(C->data, d_C, C->rows * C->cols * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        return;
    }

    // Divide matrices into quadrants
    int n = blockSize / 2;
    Matrix A11(n, n), A12(n, n), A21(n, n), A22(n, n);
    Matrix B11(n, n), B12(n, n), B21(n, n), B22(n, n);
    Matrix C11(n, n), C12(n, n), C21(n, n), C22(n, n);
    Matrix M1(n, n), M2(n, n), M3(n, n), M4(n, n), M5(n, n), M6(n, n), M7(n, n);
    Matrix temp1(n, n), temp2(n, n);

    // Partition matrices
    #pragma omp parallel for collapse(2) num_threads(NUM_THREADS)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int idx = i * blockSize + j;
            int idx_n = i * n + j;
            A11.data[idx_n] = A->data[idx];
            A12.data[idx_n] = A->data[idx + n];
            A21.data[idx_n] = A->data[idx + blockSize * n];
            A22.data[idx_n] = A->data[idx + blockSize * n + n];
            B11.data[idx_n] = B->data[idx];
            B12.data[idx_n] = B->data[idx + n];
            B21.data[idx_n] = B->data[idx + blockSize * n];
            B22.data[idx_n] = B->data[idx + blockSize * n + n];
        }
    }

    // Strassen's seven multiplications
    // M1 = (A11 + A22) * (B11 + B22)
    matrixAdd(A11.data, A22.data, temp1.data, n, n);
    matrixAdd(B11.data, B22.data, temp2.data, n, n);
    strassenBlock(&temp1, &temp2, &M1, n, handle, stream);

    // M2 = (A21 + A22) * B11
    matrixAdd(A21.data, A22.data, temp1.data, n, n);
    strassenBlock(&temp1, &B11, &M2, n, handle, stream);

    // M3 = A11 * (B12 - B22)
    matrixAdd(B12.data, B22.data, temp2.data, n, n, true);
    strassenBlock(&A11, &temp2, &M3, n, handle, stream);

    // M4 = A22 * (B21 - B11)
    matrixAdd(B21.data, B11.data, temp2.data, n, n, true);
    strassenBlock(&A22, &temp2, &M4, n, handle, stream);

    // M5 = (A11 + A12) * B22
    matrixAdd(A11.data, A12.data, temp1.data, n, n);
    strassenBlock(&temp1, &B22, &M5, n, handle, stream);

    // M6 = (A21 - A11) * (B11 + B12)
    matrixAdd(A21.data, A11.data, temp1.data, n, n, true);
    matrixAdd(B11.data, B12.data, temp2.data, n, n);
    strassenBlock(&temp1, &temp2, &M6, n, handle, stream);

    // M7 = (A12 - A22) * (B21 + B22)
    matrixAdd(A12.data, A22.data, temp1.data, n, n, true);
    matrixAdd(B21.data, B22.data, temp2.data, n, n);
    strassenBlock(&temp1, &temp2, &M7, n, handle, stream);

    // Compute C quadrants
    // C11 = M1 + M4 - M5 + M7
    matrixAdd(M1.data, M4.data, temp1.data, n, n);
    matrixAdd(temp1.data, M5.data, temp2.data, n, n, true);
    matrixAdd(temp2.data, M7.data, C11.data, n, n);

    // C12 = M3 + M5
    matrixAdd(M3.data, M5.data, C12.data, n, n);

    // C21 = M2 + M4
    matrixAdd(M2.data, M4.data, C21.data, n, n);

    // C22 = M1 - M2 + M3 + M6
    matrixAdd(M1.data, M2.data, temp1.data, n, n, true);
    matrixAdd(temp1.data, M3.data, temp2.data, n, n);
    matrixAdd(temp2.data, M6.data, C22.data, n, n);

    // Combine results into C
    #pragma omp parallel for collapse(2) num_threads(NUM_THREADS)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int idx = i * blockSize + j;
            int idx_n = i * n + j;
            C->data[idx] = C11.data[idx_n];
            C->data[idx + n] = C12.data[idx_n];
            C->data[idx + blockSize * n] = C21.data[idx_n];
            C->data[idx + blockSize * n + n] = C22.data[idx_n];
        }
    }
}

// Slave worker function
void slaveWorker(std::queue<Task>& Qin, std::queue<Task>& Qout, cublasHandle_t handle, cudaStream_t stream, int gpuId) {
    CUDA_CHECK(cudaSetDevice(gpuId));
    bool done = false;
    while (!done) {
        Task task;
        bool hasTask = false;
        #pragma omp critical
        {
            if (!Qin.empty()) {
                task = Qin.front();
                Qin.pop();
                hasTask = true;
            } else {
                done = true;
            }
        }
        if (!hasTask) break;
        strassenBlock(task.A, task.B, task.C, task.blockSize, handle, stream);
        #pragma omp critical
        {
            Qout.push(task);
        }
    }
}

// Master function to perform block-based decomposition and task distribution
void hpMax(Matrix* A, Matrix* B, Matrix* C, int n) {
    // Initialize CUDA and CUBLAS
    std::vector<cublasHandle_t> handles(NUM_GPUS);
    std::vector<std::vector<cudaStream_t>> streams(NUM_GPUS, std::vector<cudaStream_t>(NUM_STREAMS_PER_GPU));
    for (int g = 0; g < NUM_GPUS; ++g) {
        CUDA_CHECK(cudaSetDevice(g));
        CUBLAS_CHECK(cublasCreate(&handles[g]));
        for (int s = 0; s < NUM_STREAMS_PER_GPU; ++s) {
            CUDA_CHECK(cudaStreamCreate(&streams[g][s]));
        }
    }

    // Block-based decomposition
    int blockSize = 2 * CUTOFF_SIZE;
    int numBlocks = (n + blockSize - 1) / blockSize;
    std::vector<std::vector<Matrix*>> subA(numBlocks, std::vector<Matrix*>(numBlocks));
    std::vector<std::vector<Matrix*>> subB(numBlocks, std::vector<Matrix*>(numBlocks));
    std::vector<std::vector<Matrix*>> subC(numBlocks, std::vector<Matrix*>(numBlocks));

    // Allocate sub-matrices
    for (int i = 0; i < numBlocks; ++i) {
        for (int j = 0; j < numBlocks; ++j) {
            int rows = std::min(blockSize, n - i * blockSize);
            int cols = std::min(blockSize, n - j * blockSize);
            subA[i][j] = new Matrix(rows, cols);
            subB[i][j] = new Matrix(rows, cols);
            subC[i][j] = new Matrix(rows, cols);
        }
    }

    // Copy data to sub-matrices
    #pragma omp parallel for collapse(2) num_threads(NUM_THREADS)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int blockI = i / blockSize;
            int blockJ = j / blockSize;
            int subI = i % blockSize;
            int subJ = j % blockSize;
            if (i < A->rows && j < A->cols)
                subA[blockI][blockJ]->data[subI * blockSize + subJ] = A->data[i * A->cols + j];
            if (i < B->rows && j < B->cols)
                subB[blockJ][blockI]->data[subI * blockSize + subJ] = B->data[i * B->cols + j];
        }
    }

    // Create task queue
    std::queue<Task> Qin, Qout;
    for (int i = 0; i < numBlocks; ++i) {
        for (int j = 0; j < numBlocks; ++j) {
            for (int k = 0; k < numBlocks; ++k) {
                Task task = {i, j, subA[i][k], subB[k][j], subC[i][j], blockSize};
                Qin.push(task);
            }
        }
    }

    // Distribute tasks to slave workers
    #pragma omp parallel num_threads(NUM_THREADS)
    {
        int threadId = omp_get_thread_num();
        int gpuId = threadId % NUM_GPUS;
        int streamId = (threadId / NUM_GPUS) % NUM_STREAMS_PER_GPU;
        slaveWorker(Qin, Qout, handles[gpuId], streams[gpuId][streamId], gpuId);
    }

    // Collect results
    while (!Qout.empty()) {
        Task task = Qout.front();
        Qout.pop();
        int i = task.i, j = task.j;
        #pragma omp parallel for collapse(2) num_threads(NUM_THREADS)
        for (int r = 0; r < task.C->rows; ++r) {
            for (int c = 0; c < task.C->cols; ++c) {
                int globalR = i * blockSize + r;
                int globalC = j * blockSize + c;
                if (globalR < C->rows && globalC < C->cols)
                    C->data[globalR * C->cols + globalC] += task.C->data[r * task.C->cols + c];
            }
        }
    }

    // Clean up
    for (int i = 0; i < numBlocks; ++i) {
        for (int j = 0; j < numBlocks; ++j) {
            delete subA[i][j];
            delete subB[i][j];
            delete subC[i][j];
        }
    }
    for (int g = 0; g < NUM_GPUS; ++g) {
        for (int s = 0; s < NUM_STREAMS_PER_GPU; ++s) {
            CUDA_CHECK(cudaStreamDestroy(streams[g][s]));
        }
        CUBLAS_CHECK(cublasDestroy(handles[g]));
    }
}

// Function to initialize matrix with random values
void initializeMatrix(Matrix* mat) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dis(0.0, 1.0);
    for (int i = 0; i < mat->rows * mat->cols; ++i) {
        mat->data[i] = dis(gen);
    }
}

// Function to perform standard matrix multiplication on CPU
void standardMatrixMul(Matrix* A, Matrix* B, Matrix* C) {
    #pragma omp parallel for collapse(2) num_threads(NUM_THREADS)
    for (int i = 0; i < A->rows; ++i) {
        for (int j = 0; j < B->cols; ++j) {
            double sum = 0.0;
            for (int k = 0; k < A->cols; ++k) {
                sum += A->data[i * A->cols + k] * B->data[k * B->cols + j];
            }
            C->data[i * C->cols + j] = sum;
        }
    }
}

// Main function
int main() {
    int n = 1024; // Matrix size (power of 2)
    Matrix A(n, n), B(n, n), C(n, n), C_expected(n, n);
    initializeMatrix(&A);
    initializeMatrix(&B);

    auto start = std::chrono::high_resolution_clock::now();
    hpMax(&A, &B, &C, n);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end - start;
    std::cout << "Matrix multiplication time: " << duration.count() << " seconds" << std::endl;

    // Verify correctness
    standardMatrixMul(&A, &B, &C_expected);
    bool correct = true;
    std::cout << "\nFirst few elements of Strassen result:" << std::endl;
    for (int i = 0; i < std::min(3, n); ++i) {
        for (int j = 0; j < std::min(3, n); ++j) {
            std::cout << C.data[i * n + j] << " ";
        }
        std::cout << std::endl;
    }
    
    std::cout << "\nFirst few elements of Expected result:" << std::endl;
    for (int i = 0; i < std::min(3, n); ++i) {
        for (int j = 0; j < std::min(3, n); ++j) {
            std::cout << C_expected.data[i * n + j] << " ";
        }
        std::cout << std::endl;
    }

    std::cout << "\nChecking for differences..." << std::endl;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double diff = std::abs(C.data[i * n + j] - C_expected.data[i * n + j]);
            if (diff > 1e-10) {
                std::cout << "Mismatch at position (" << i << "," << j << "):" << std::endl;
                std::cout << "Strassen: " << C.data[i * n + j] << std::endl;
                std::cout << "Expected: " << C_expected.data[i * n + j] << std::endl;
                std::cout << "Difference: " << diff << std::endl;
                correct = false;
                break;
            }
        }
        if (!correct) break;
    }
    std::cout << "\nCorrectness check: " << (correct ? "Passed" : "Failed") << std::endl;

    return 0;
}