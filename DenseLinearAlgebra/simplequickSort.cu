#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <random>

__global__ void quicksort_v2(int* arr, int low, int high){
    // Add base case to prevent infinite recursion
    if(low >= high){
        return;
    }
    
    int pivot = arr[high];

    int leftptr = low;
    int rightptr = high;
    while(leftptr< rightptr){
        while(arr[leftptr]<=pivot && leftptr<rightptr){
            leftptr++;
        }
        while(arr[rightptr]>=pivot && leftptr<rightptr){
            rightptr--;
        }
        int temp = arr[leftptr];
        arr[leftptr] = arr[rightptr];
        arr[rightptr] = temp;
    }
    int temp = arr[leftptr];
    arr[leftptr] = arr[high];
    arr[high] = temp;
    // partittion is done 
    cudaStream_t s1;
    cudaStreamCreateWithFlags(&s1,cudaStreamNonBlocking);
    quicksort_v2<<<1,1,0,s1>>>(arr,low,leftptr-1);
    cudaStreamDestroy(s1);
    cudaStream_t s2;
    cudaStreamCreateWithFlags(&s2,cudaStreamNonBlocking);
    quicksort_v2<<<1,1,0,s2>>>(arr,leftptr+1,high);
    cudaStreamDestroy(s2);
}

// CPU version for verification
void cpu_quicksort(std::vector<int>& arr, int low, int high) {
    if (low >= high) return;
    
    int pivot = arr[high];
    int leftptr = low;
    int rightptr = high;
    
    while (leftptr < rightptr) {
        while (arr[leftptr] <= pivot && leftptr < rightptr) {
            leftptr++;
        }
        while (arr[rightptr] >= pivot && leftptr < rightptr) {
            rightptr--;
        }
        std::swap(arr[leftptr], arr[rightptr]);
    }
    std::swap(arr[leftptr], arr[high]);
    
    cpu_quicksort(arr, low, leftptr - 1);
    cpu_quicksort(arr, leftptr + 1, high);
}

int main() {
    // Test parameters
    const int n = 1000;
    std::vector<int> h_data(n);
    
    // Initialize with random data
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(1, 1000);
    
    for (int i = 0; i < n; i++) {
        h_data[i] = dis(gen);
    }
    
    // Create a copy for CPU verification
    std::vector<int> h_data_cpu = h_data;
    
    // Allocate GPU memory
    int* d_data;
    cudaMalloc(&d_data, n * sizeof(int));
    
    // Copy data to GPU
    cudaMemcpy(d_data, h_data.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    
    std::cout << "Original array (first 10 elements): ";
    for (int i = 0; i < std::min(10, n); i++) {
        std::cout << h_data[i] << " ";
    }
    std::cout << std::endl;
    
    // Launch GPU quicksort
    std::cout << "Running GPU quicksort..." << std::endl;
    quicksort_v2<<<1, 1>>>(d_data, 0, n - 1);
    
    // Wait for GPU to finish
    cudaDeviceSynchronize();
    
    // Copy result back to host
    cudaMemcpy(h_data.data(), d_data, n * sizeof(int), cudaMemcpyDeviceToHost);
    
    // Sort with CPU for verification
    std::cout << "Running CPU quicksort for verification..." << std::endl;
    cpu_quicksort(h_data_cpu, 0, n - 1);
    
    // Verify results
    bool correct = true;
    for (int i = 0; i < n; i++) {
        if (h_data[i] != h_data_cpu[i]) {
            std::cout << "Mismatch at index " << i << ": GPU=" << h_data[i] 
                      << ", CPU=" << h_data_cpu[i] << std::endl;
            correct = false;
            break;
        }
    }
    
    // Check if sorted
    bool sorted = true;
    for (int i = 1; i < n; i++) {
        if (h_data[i] < h_data[i-1]) {
            std::cout << "Not sorted at index " << i << ": " << h_data[i-1] 
                      << " > " << h_data[i] << std::endl;
            sorted = false;
            break;
        }
    }
    
    std::cout << "GPU sorted array (first 10 elements): ";
    for (int i = 0; i < std::min(10, n); i++) {
        std::cout << h_data[i] << " ";
    }
    std::cout << std::endl;
    
    std::cout << "CPU sorted array (first 10 elements): ";
    for (int i = 0; i < std::min(10, n); i++) {
        std::cout << h_data_cpu[i] << " ";
    }
    std::cout << std::endl;
    
    if (correct && sorted) {
        std::cout << "SUCCESS: GPU quicksort works correctly!" << std::endl;
    } else {
        std::cout << "FAILURE: GPU quicksort has issues!" << std::endl;
    }
    
    // Cleanup
    cudaFree(d_data);
    
    return 0;
}