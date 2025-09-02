# GEMM Algorithms: Ring Allgather vs Reduce Scatter

This repository contains two different implementations of distributed matrix multiplication using CUDA and MPI:

## 1. Ring Allgather GEMM (`cublaslt_ring_allgather_gemm.cu`)

### **Algorithm Overview:**
- **Matrix Distribution:**
  - Matrix A: Row-partitioned across processors
  - Matrix B: Column-partitioned across processors
  - Matrix C: Row-partitioned like A

### **Communication Pattern:**
- Uses **ring communication** to rotate B panels among processors
- Each processor computes with its local A and the current B panel
- B panels are passed around the ring in a coordinated manner

### **Advantages:**
- **Memory Efficient:** Each processor only stores a portion of B
- **Scalable:** Memory usage scales with problem size / number of processors
- **Good for Large B:** When B matrix is very large, this approach saves memory

### **Disadvantages:**
- **Higher Communication:** Multiple rounds of communication (size rounds)
- **Sequential Dependencies:** Each step depends on previous communication
- **Complex Coordination:** Requires careful ring communication setup

### **Best Use Cases:**
- Large B matrices that don't fit in memory
- Memory-constrained environments
- When communication bandwidth is high relative to computation

---

## 2. GEMM + Reduce Scatter (`cublaslt_gemm_reduce_scatter.cu`)

### **Algorithm Overview:**
- **Matrix Distribution:**
  - Matrix A: Row-partitioned across processors
  - Matrix B: **Replicated** across all processors
  - Matrix C: Row-partitioned like A

### **Communication Pattern:**
- Each processor computes **full local GEMM** with its A rows and complete B
- Uses **reduce scatter** to collect and distribute final results
- Single communication phase at the end

### **Advantages:**
- **Simple Communication:** Only one reduce scatter operation
- **Parallel Computation:** All processors can compute independently
- **Lower Latency:** No sequential dependencies
- **Easier to Implement:** Simpler communication pattern

### **Disadvantages:**
- **Memory Overhead:** Each processor stores full B matrix
- **Less Scalable:** Memory usage grows with number of processors
- **Higher Memory Bandwidth:** More data movement to/from GPU

### **Best Use Cases:**
- Small to medium B matrices
- When memory is not a constraint
- When communication latency is high
- Simpler parallelization requirements

---

## **Performance Comparison**

### **Memory Usage:**
```
Ring Allgather:    O(M*K + K*N/size + M*N/size) per processor
Reduce Scatter:    O(M*K/size + K*N + M*N/size) per processor
```

### **Communication:**
```
Ring Allgather:    O(size) rounds of communication
Reduce Scatter:    O(1) reduce scatter operation
```

### **Computation:**
```
Ring Allgather:    Sequential, dependent on communication
Reduce Scatter:    Fully parallel, independent computation
```

---

## **Compilation and Usage**

### **Ring Allgather:**
```bash
nvcc -O3 -std=c++17 cublaslt_ring_allgather_gemm.cu \
     -I/usr/local/openmpi/5.0.2_gcc-12.2.0/include \
     -L/usr/local/openmpi/5.0.2_gcc-12.2.0/lib \
     -lmpi -lcudart -lcublasLt -lcublas \
     -o cublaslt_ring_allgather_gemm

mpirun -np P ./cublaslt_ring_allgather_gemm M K N
```

### **Reduce Scatter:**
```bash
nvcc -O3 -std=c++17 cublaslt_gemm_reduce_scatter.cu \
     -I/usr/local/openmpi/5.0.2_gcc-12.2.0/include \
     -L/usr/local/openmpi/5.0.2_gcc-12.2.0/lib \
     -lmpi -lcudart -lcublasLt -lcublas \
     -o cublaslt_gemm_reduce_scatter

mpirun -np P ./cublaslt_gemm_reduce_scatter M K N
```

---

## **Choosing the Right Algorithm**

### **Use Ring Allgather when:**
- B matrix is very large
- Memory is limited
- Communication bandwidth is high
- You need memory scalability

### **Use Reduce Scatter when:**
- B matrix is small to medium
- Memory is not a constraint
- You want simpler implementation
- Communication latency is high
- You need maximum parallelization

---

## **Technical Details**

Both implementations:
- Use **cuBLASLt** for high-performance GPU matrix multiplication
- Support **row-major** matrix layouts
- Coordinate **single GPU access** among multiple MPI processes
- Include **correctness verification** against reference computation
- Handle **block distribution** of matrices across processors

The choice between algorithms depends on your specific requirements for memory usage, communication patterns, and performance characteristics. 