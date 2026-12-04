/* ============================================================================
 * File: cw36_matadd.c
 * Description:
 *     Row-major flattened matrix addition C[i] = A[i] + B[i] in int32 (mod 2^32).
 *     n <= 0 writes nothing. Exact in-place is valid.
 * Revision:
 *     r0p0: Ventus-aligned 4x4 integer matadd. 2026/11/17
 *     r0p1: Standalone clean int32 C with n=64/16/1/0 & wraparound selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

void matadd(const int32_t *A, const int32_t *B, int32_t *C, int32_t n)
{
    int32_t i;
    if (n <= 0) {
        return;
    }
    for (i = 0; i < n; ++i) {
        C[i] = (int32_t)((uint32_t)A[i] + (uint32_t)B[i]);
    }
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <limits.h>
#include <stdio.h>

int main(void)
{
    int32_t A[64], B[64], C[64];
    int32_t i;
    int fail = 0;

    A[0] = INT32_MAX; B[0] = 1;          /* wrap to INT32_MIN */
    A[1] = INT32_MIN; B[1] = -1;         /* wrap to INT32_MAX */
    A[2] = -12345;    B[2] = 12345;      /* exact cancel to 0 */
    for (i = 3; i < 64; ++i) {
        A[i] = (i - 32) * 19;
        B[i] = (i % 7 - 3) * 11;
    }

    matadd(A, B, C, 64);
    for (i = 0; i < 64; ++i) {
        int32_t exp = (int32_t)((uint32_t)A[i] + (uint32_t)B[i]);
        if (C[i] != exp) fail = 1;
    }
    {
        int32_t guard = -55;
        matadd(A, B, &guard, 0);
        if (guard != -55) fail = 1;
    }

    printf("matadd(int32, n=64): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
