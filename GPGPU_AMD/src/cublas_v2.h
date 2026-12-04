#ifndef ARCH_PPA_AMD_CUBLAS_V2_H
#define ARCH_PPA_AMD_CUBLAS_V2_H

#include <hipblas/hipblas.h>

typedef hipblasHandle_t cublasHandle_t;
typedef hipblasStatus_t cublasStatus_t;
typedef hipblasOperation_t cublasOperation_t;
typedef hipblasComputeType_t cublasComputeType_t;
typedef hipblasGemmAlgo_t cublasGemmAlgo_t;

#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32F_PEDANTIC HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32F_FAST_TF32 HIPBLAS_COMPUTE_32F
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP HIPBLAS_GEMM_DEFAULT

#define CUBLAS_DEFAULT_MATH 0
#define CUBLAS_PEDANTIC_MATH 1
#define CUBLAS_TF32_TENSOR_OP_MATH 2

#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasSgemv hipblasSgemv
#define cublasSgemm hipblasSgemm
#define cublasSgemmStridedBatched hipblasSgemmStridedBatched
#define cublasGemmEx hipblasGemmEx
#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx

inline cublasStatus_t cublasSetMathMode(cublasHandle_t, int) {
  return CUBLAS_STATUS_SUCCESS;
}

#endif  // ARCH_PPA_AMD_CUBLAS_V2_H
