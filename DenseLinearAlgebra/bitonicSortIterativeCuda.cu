#include <iostream>
#include <algorithm>
#include <cuda_runtime.h>
#include <chrono>
#include <random>
// implementing bitonic sort without recusrion 
using namespace std;
__device__ void swap(int *a, int *b){
    int temp = *a;
    *a = *b;
    *b = temp;
}
__global__ void bitonicSortKernel(int *a, int n, int start, int len, int distance, bool ascending){
    
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if ((i >= start) && (i< start+len -distance)){
        if((ascending&& a[i]>a[i+distance]) || (!ascending && a[i]<a[i+distance])){
            swap(&a[i],&a[i+distance]);
        }
    }
}
void bitonicSort(int a[], int n){
    int *d_a;
    cudaMalloc(&d_a,n*sizeof(int));
    cudaMemcpy(d_a,a,n*sizeof(int),cudaMemcpyHostToDevice);
    int nThreads = 256;
    int nBlocks = (n+nThreads-1)/nThreads;
    for (int len=2 ; len<=n ; len*=2){
        for (int start=0; start<n; start+=len){
            bool ascending = (start/len)%2==0;
            // segement 0 ascending ,segement 1 descending ,segment 2 ascending and so on 
            for (int distance=len/2; distance>0; distance/=2){
                bitonicSortKernel<<<nBlocks,nThreads>>>(d_a,n,start,len,distance,ascending);
            }
            cudaDeviceSynchronize();
        }
    }
    cudaMemcpy(a,d_a,n*sizeof(int),cudaMemcpyDeviceToHost);
    cudaFree(d_a);
}
int main(){
    // Test with a bigger array
    const int n = 1024; // 2^10 for bitonic sort efficiency
    int *a = new int[n];
    
    // Initialize with random values
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(1, 1000);
    
    for (int i = 0; i < n; i++) {
        a[i] = dis(gen);
    }
    
    // Print first 10 elements before sorting
    cout << "Before sorting (first 10 elements): ";
    for (int i = 0; i < 10; i++) {
        cout << a[i] << " ";
    }
    cout << endl;
    
    // Time the sorting
    auto start = std::chrono::high_resolution_clock::now();
    bitonicSort(a, n);
    auto end = std::chrono::high_resolution_clock::now();
    
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    // Print first 10 elements after sorting
    cout << "After sorting (first 10 elements): ";
    for (int i = 0; i < 10; i++) {
        cout << a[i] << " ";
    }
    cout << endl;
    
    // Verify sorting is correct
    bool isSorted = true;
    for (int i = 1; i < n; i++) {
        if (a[i] < a[i-1]) {
            isSorted = false;
            break;
        }
    }
    
    cout << "Array size: " << n << endl;
    cout << "Sorting time: " << duration.count() << " microseconds" << endl;
    cout << "Correctly sorted: " << (isSorted ? "Yes" : "No") << endl;
    
    delete[] a;
    return 0;
}