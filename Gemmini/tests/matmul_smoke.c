/*
 * Gemmini 冒烟测试：调用 tiled_matmul_auto()（自动切 tile 的调度接口），
 * 计算 C = A * I，再和输入 A 比较。
 *
 * 本文件只依赖环境包内的 Gemmini 头文件，不依赖宿主工程的 abc.c。
 * 元素类型由 gemmini_params.h 决定（当前配置为 int8，DIM=16）。
 */
#include <stdint.h>
#include <stdio.h>

#include "include/gemmini.h"

#ifndef MAT_DIM
#define MAT_DIM 16
#endif

static inline uint64_t read_cycles(void)
{
    uint64_t cycles;
    __asm__ __volatile__("rdcycle %0" : "=r"(cycles));
    return cycles;
}

int main(void)
{
    static elem_t A[MAT_DIM][MAT_DIM] row_align(1);
    static elem_t B[MAT_DIM][MAT_DIM] row_align(1);
    static elem_t C[MAT_DIM][MAT_DIM] row_align(1);

    int i, j;
    int mismatch = 0;
    uint64_t t0, t1;

    printf("GEMMINI_TEST start dim=%d elem=int8\n", MAT_DIM);
    gemmini_flush(0);

    for (i = 0; i < MAT_DIM; i++) {
        for (j = 0; j < MAT_DIM; j++) {
            A[i][j] = (elem_t)((i + j) % 3);
            B[i][j] = (elem_t)(i == j ? 1 : 0);
            C[i][j] = (elem_t)(-1);
        }
    }

    t0 = read_cycles();
    tiled_matmul_auto(MAT_DIM, MAT_DIM, MAT_DIM,
                      (const elem_t *)A, (const elem_t *)B,
                      NULL, (elem_t *)C,
                      MAT_DIM, MAT_DIM, MAT_DIM, MAT_DIM,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false,
                      false, false,
                      0,
                      WS);
    gemmini_fence();
    t1 = read_cycles();

    for (i = 0; i < MAT_DIM; i++) {
        for (j = 0; j < MAT_DIM; j++) {
            if (C[i][j] != A[i][j]) {
                if (mismatch < 8) {
                    printf("mismatch C[%d][%d]=%d expect=%d\n",
                           i, j, (int)C[i][j], (int)A[i][j]);
                }
                mismatch++;
            }
        }
    }

    /* newlib-nano 的 printf 不支持 %llu；RV64 上 unsigned long 即 64 位。 */
    printf("cycles = %lu\n", (unsigned long)(t1 - t0));
    printf("mismatch = %d\n", mismatch);
    if (mismatch != 0) {
        printf("GEMMINI_TEST FAIL\n");
        return 1;
    }
    printf("GEMMINI_TEST PASS\n");
    return 0;
}
