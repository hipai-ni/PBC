#ifndef GEMMINI_BENCH_H
#define GEMMINI_BENCH_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef GEMMINI_USE_ROCC
#include "include/gemmini.h"
#endif

/*
 * 统一裸机基准测试公共头（RV64GC + newlib-nano HTIF）。
 * 约定：
 *   1. 使用 64 位 rdcycle / rdinstret 读取硬件周期与退休指令数，避免 32 位截断。
 *   2. 同时报告纯计算内核周期 (CYCLES) 与含数据转换/排布的端到端周期 (E2E_CYCLES)。
 *   3. 浮点校验通过 IEEE-754 位模式检查 NaN/Inf，杜绝 NaN 漏判。
 *   4. newlib-nano printf 不支持 %llu 且默认不启用 %f，统一使用 %lu / %d 输出。
 *   5. 所有大数组请在测试文件中声明为 static（落 .bss），避免触发 htif.ld 24 KB 栈上限。
 */

static inline uint64_t gemmini_rdcycle(void)
{
    uint64_t c = 0;
#if defined(__riscv)
    __asm__ __volatile__("rdcycle %0" : "=r"(c) :: "memory");
#endif
    return c;
}

static inline uint64_t gemmini_rdinstret(void)
{
    uint64_t i = 0;
#if defined(__riscv)
    __asm__ __volatile__("rdinstret %0" : "=r"(i) :: "memory");
#endif
    return i;
}

/* 位级 IEEE-754 有限数检查，不受编译优化选项影响 */
static inline int gemmini_is_finite_f32(float x)
{
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

static inline uint32_t gemmini_f32_to_u32(float x)
{
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}

static inline float gemmini_u32_to_f32(uint32_t bits)
{
    float x = 0.0f;
    memcpy(&x, &bits, sizeof(x));
    return x;
}

/* 将最大绝对误差按四舍五入量化为 1e-6 整型单位输出（0 表示误差 < 0.5e-6；具体通过由 gemmini_check_f32 的 tol 判定） */
static inline uint32_t gemmini_abs_f32_to_u32_e6(float err)
{
    if (!gemmini_is_finite_f32(err)) {
        return 4294967295u;
    }
    if (err < 0.0f) {
        err = -err;
    }
    double scaled = (double)err * 1000000.0 + 0.5;
    if (scaled >= 4294967295.0) {
        return 4294967295u;
    }
    return (uint32_t)scaled;
}

/* 返回 1 表示不匹配（含 NaN/Inf），返回 0 表示在容差内匹配 */
static inline int gemmini_check_f32(float got, float ref, float tol,
                                    float *max_err, int *nan_or_inf)
{
    if (!gemmini_is_finite_f32(got) || !gemmini_is_finite_f32(ref)) {
        if (nan_or_inf) {
            (*nan_or_inf)++;
        }
        return 1;
    }
    float err = got >= ref ? (got - ref) : (ref - got);
    if (!gemmini_is_finite_f32(err)) {
        if (nan_or_inf) {
            (*nan_or_inf)++;
        }
        return 1;
    }
    if (max_err && err > *max_err) {
        *max_err = err;
    }
    return !(err <= tol);
}

static inline int gemmini_emit_report(const char *case_id,
                                      const char *mode,
                                      const char *scale_desc,
                                      const char *work_unit,
                                      uint64_t work_count,
                                      uint64_t kernel_cycles,
                                      uint64_t kernel_instret,
                                      uint64_t e2e_cycles,
                                      uint64_t e2e_instret,
                                      int mismatch,
                                      int nan_or_inf,
                                      uint32_t max_err_e6,
                                      const char *note)
{
    int ok = (mismatch == 0 && nan_or_inf == 0);
    uint64_t cyc_x1000 = work_count ? (kernel_cycles * 1000ul) / work_count : 0ul;
    uint64_t e2e_x1000 = work_count ? (e2e_cycles * 1000ul) / work_count : 0ul;
    printf("GEMMINI_REPORT_BEGIN\n");
    printf("CASE_ID=%s\n", case_id);
    printf("MODE=%s\n", mode);
    printf("SCALE=%s\n", scale_desc);
    printf("WORK_UNIT=%s\n", work_unit);
    printf("WORK_COUNT=%lu\n", (unsigned long)work_count);
    printf("CYCLES=%lu\n", (unsigned long)kernel_cycles);
    printf("INSTRET=%lu\n", (unsigned long)kernel_instret);
    printf("E2E_CYCLES=%lu\n", (unsigned long)e2e_cycles);
    printf("E2E_INSTRET=%lu\n", (unsigned long)e2e_instret);
    printf("CYCLES_PER_WORK_X1000=%lu\n", (unsigned long)cyc_x1000);
    printf("E2E_CYCLES_PER_WORK_X1000=%lu\n", (unsigned long)e2e_x1000);
    printf("MISMATCH=%d\n", mismatch);
    printf("NAN_OR_INF=%d\n", nan_or_inf);
    printf("MAX_ABS_ERR_E6=%lu\n", (unsigned long)max_err_e6);
    printf("NOTE=%s\n", note ? note : "");
    printf("STATUS=%s\n", ok ? "PASS" : "FAIL");
    printf("GEMMINI_REPORT_END\n");
    printf("%s\n", ok ? "GEMMINI_CASE_PASS" : "GEMMINI_CASE_FAIL");
    return ok ? 0 : 1;
}

#endif /* GEMMINI_BENCH_H */
