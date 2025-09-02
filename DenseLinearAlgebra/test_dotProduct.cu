#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

// Include the dotProduct function from vectorizedDotProduct.cu
extern "C" float dotProduct(const float *x, const float *y, int n);

// CPU reference implementation for verification
float cpuDotProduct(const float *x, const float *y, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += x[i] * y[i];
    }
    return sum;
}

// Generate random float array
void generateRandomArray(float *arr, int n, float min_val = -10.0f, float max_val = 10.0f) {
    for (int i = 0; i < n; i++) {
        arr[i] = min_val + (float)rand() / RAND_MAX * (max_val - min_val);
    }
}

// Generate constant array
void generateConstantArray(float *arr, int n, float value) {
    for (int i = 0; i < n; i++) {
        arr[i] = value;
    }
}

// Test function with error checking
bool testDotProduct(int n, const char *test_name) {
    printf("\n=== %s (n=%d) ===\n", test_name, n);
    
    // Allocate host memory
    float *h_x = (float*)malloc(n * sizeof(float));
    float *h_y = (float*)malloc(n * sizeof(float));
    
    if (!h_x || !h_y) {
        printf("Memory allocation failed!\n");
        return false;
    }
    
    // Generate test data
    generateRandomArray(h_x, n);
    generateRandomArray(h_y, n);
    
    // Compute reference result on CPU
    float cpu_result = cpuDotProduct(h_x, h_y, n);
    
    // Compute result using GPU kernel
    float gpu_result = dotProduct(h_x, h_y, n);
    
    // Check for CUDA errors
    cudaError_t cudaError = cudaGetLastError();
    if (cudaError != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(cudaError));
        free(h_x);
        free(h_y);
        return false;
    }
    
    // Compare results
    float abs_error = fabs(gpu_result - cpu_result);
    float rel_error = abs_error / (fabs(cpu_result) + 1e-6f);
    
    printf("CPU Result: %f\n", cpu_result);
    printf("GPU Result: %f\n", gpu_result);
    printf("Absolute Error: %e\n", abs_error);
    printf("Relative Error: %e\n", rel_error);
    
    bool passed = (rel_error < 1e-6f);
    printf("Test %s: %s\n", test_name, passed ? "PASSED" : "FAILED");
    
    free(h_x);
    free(h_y);
    return passed;
}

// Test with specific values
bool testSpecificValues() {
    printf("\n=== Test with Specific Values ===\n");
    
    int n = 16;
    float *h_x = (float*)malloc(n * sizeof(float));
    float *h_y = (float*)malloc(n * sizeof(float));
    
    // Create simple test case: all ones
    for (int i = 0; i < n; i++) {
        h_x[i] = 1.0f;
        h_y[i] = 1.0f;
    }
    
    float cpu_result = cpuDotProduct(h_x, h_y, n);
    float gpu_result = dotProduct(h_x, h_y, n);
    
    printf("Expected result (all ones): %f\n", cpu_result);
    printf("GPU result: %f\n", gpu_result);
    
    bool passed = (fabs(gpu_result - cpu_result) < 1e-6f);
    printf("Specific values test: %s\n", passed ? "PASSED" : "FAILED");
    
    free(h_x);
    free(h_y);
    return passed;
}

// Test edge cases
bool testEdgeCases() {
    printf("\n=== Edge Cases Tests ===\n");
    bool all_passed = true;
    
    // Test with size 1
    float x1[1] = {2.5f};
    float y1[1] = {3.0f};
    float cpu1 = cpuDotProduct(x1, y1, 1);
    float gpu1 = dotProduct(x1, y1, 1);
    bool test1 = (fabs(gpu1 - cpu1) < 1e-6f);
    printf("Size 1 test: %s (CPU: %f, GPU: %f)\n", test1 ? "PASSED" : "FAILED", cpu1, gpu1);
    all_passed &= test1;
    
    // Test with size 4 (exactly one float4)
    float x4[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float y4[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    float cpu4 = cpuDotProduct(x4, y4, 4);
    float gpu4 = dotProduct(x4, y4, 4);
    bool test4 = (fabs(gpu4 - cpu4) < 1e-6f);
    printf("Size 4 test: %s (CPU: %f, GPU: %f)\n", test4 ? "PASSED" : "FAILED", cpu4, gpu4);
    all_passed &= test4;
    
    // Test with size 8 (exactly two float4s)
    float x8[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    float y8[8] = {9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f};
    float cpu8 = cpuDotProduct(x8, y8, 8);
    float gpu8 = dotProduct(x8, y8, 8);
    bool test8 = (fabs(gpu8 - cpu8) < 1e-6f);
    printf("Size 8 test: %s (CPU: %f, GPU: %f)\n", test8 ? "PASSED" : "FAILED", cpu8, gpu8);
    all_passed &= test8;
    
    return all_passed;
}

int main() {
    printf("Testing Vectorized Dot Product Kernel\n");
    printf("====================================\n");
    
    // Set random seed
    srand(time(NULL));
    
    bool all_tests_passed = true;
    
    // Test specific values
    all_tests_passed &= testSpecificValues();
    
    // Test edge cases
    all_tests_passed &= testEdgeCases();
    
    // Test various sizes
    int test_sizes[] = {1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
    int num_sizes = sizeof(test_sizes) / sizeof(test_sizes[0]);
    
    for (int i = 0; i < num_sizes; i++) {
        char test_name[50];
        sprintf(test_name, "Random Data Test %d", i + 1);
        all_tests_passed &= testDotProduct(test_sizes[i], test_name);
    }
    
    // Test non-multiple of 4 sizes
    int non_multiple_sizes[] = {3, 7, 15, 31, 63, 127, 255, 511, 1023};
    int num_non_multiple = sizeof(non_multiple_sizes) / sizeof(non_multiple_sizes[0]);
    
    for (int i = 0; i < num_non_multiple; i++) {
        char test_name[50];
        sprintf(test_name, "Non-multiple of 4 Test %d", i + 1);
        all_tests_passed &= testDotProduct(non_multiple_sizes[i], test_name);
    }
    
    printf("\n====================================\n");
    printf("Overall Test Result: %s\n", all_tests_passed ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    printf("====================================\n");
    
    return all_tests_passed ? 0 : 1;
} 