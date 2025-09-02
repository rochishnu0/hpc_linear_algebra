# Makefile for CUDA parallel sum program

# CUDA compiler
NVCC = nvcc

# Compiler flags
NVCC_FLAGS = -O3 -arch=sm_86

# Target executable
TARGET = parallelSum

# Source files
SOURCES = parallelSum.cu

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

# Show help
help:
	@echo "Available targets:"
	@echo "  all    - Build the program (default)"
	@echo "  clean  - Remove build files"
	@echo "  run    - Build and run the program"
	@echo "  help   - Show this help message"

.PHONY: all clean run help 