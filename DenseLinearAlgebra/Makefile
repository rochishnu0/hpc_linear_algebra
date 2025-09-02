# Makefile for CUDA Matrix Multiplication Test

# CUDA compiler
NVCC = nvcc

# Compiler flags
NVCC_FLAGS = -O3 -arch=sm_60 -std=c++11

# Target executable
TARGET = matmul_test

# Source files
SOURCES = matmul_simple_tiling.cu

# Default target
all: $(TARGET)

# Compile the CUDA program
$(TARGET): $(SOURCES)
	$(NVCC) $(NVCC_FLAGS) -o $(TARGET) $(SOURCES)

# Clean build files
clean:
	rm -f $(TARGET)

# Run the program
run: $(TARGET)
	./$(TARGET)

# Show GPU information
info:
	nvidia-smi

# Check CUDA installation
check:
	$(NVCC) --version

.PHONY: all clean run info check 