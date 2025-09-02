# Makefile for ring_allgather_gemm implementations

# Compilers
MPICXX = mpicxx
NVCC = nvcc

# MPI configuration
MPI_DIR = /usr/local/openmpi/5.0.2_gcc-12.2.0
MPI_INCLUDE = $(MPI_DIR)/include
MPI_LIB = $(MPI_DIR)/lib

# Flags
CXXFLAGS = -O3 -fopenmp
NVCCFLAGS = -O3 -lcublas -lcudart
CUDA_PATH ?= /usr/local/cuda

# Default target
all: ring_allgather_gemm ring_allgather_gemm_cuda

# Original C++ version
ring_allgather_gemm: ring_allgather_gemm.cpp
	$(MPICXX) $(CXXFLAGS) -L/usr/local/lib -lblas -o $@ $<

# CUDA version
ring_allgather_gemm_cuda: ring_allgather_gemm.cu
	$(NVCC) -I$(CUDA_PATH)/include -I$(MPI_INCLUDE) -L$(CUDA_PATH)/lib64 -L$(MPI_LIB) $(NVCCFLAGS) -lmpi -o $@ $<

# Clean
clean:
	rm -f ring_allgather_gemm ring_allgather_gemm_cuda

# Run tests
test_cpp: ring_allgather_gemm
	mpirun -np 4 ./ring_allgather_gemm 100 50 80

test_cuda: ring_allgather_gemm_cuda
	mpirun -np 4 ./ring_allgather_gemm_cuda 100 50 80

# Help
help:
	@echo "Available targets:"
	@echo "  all                    - Build both versions"
	@echo "  ring_allgather_gemm    - Build C++ version"
	@echo "  ring_allgather_gemm_cuda - Build CUDA version"
	@echo "  clean                  - Remove executables"
	@echo "  test_cpp               - Test C++ version with 4 processes"
	@echo "  test_cuda              - Test CUDA version with 4 processes"
	@echo ""
	@echo "Usage:"
	@echo "  mpirun -np P ./ring_allgather_gemm M K N"
	@echo "  mpirun -np P ./ring_allgather_gemm_cuda M K N"
	@echo ""
	@echo "Example:"
	@echo "  mpirun -np 4 ./ring_allgather_gemm_cuda 1000 500 800"

.PHONY: all clean test_cpp test_cuda help 