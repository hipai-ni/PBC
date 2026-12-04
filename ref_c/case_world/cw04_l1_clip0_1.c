/* ============================================================================
 * File: cw04_l1_clip0_1.c
 * Description:
 *     Elementwise FP32 clip to [0.0f, 1.0f]:
 *         v < 0.0f -> 0.0f; v > 1.0f -> 1.0f; otherwise keep v (including -0.0f).
 *     n <= 0 writes nothing. Exact in-place (x == y) is valid.
 * Revision:
 *     r0p0: Add integer reference. 2026/09/15
 *     r0p1: Align to native FP32 [0.0f, 1.0f] clean C with non-degenerate selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

void clip0_1(const float *x, float *y, int n)
{
    int i;
    if (n <= 0) {
        return;
    }
    for (i = 0; i < n; ++i) {
        float v = x[i];
        if (v < 0.0f) {
            v = 0.0f;
        }
        if (v > 1.0f) {
            v = 1.0f;
        }
        y[i] = v;
    }
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <math.h>
#include <stdio.h>
#include <string.h>

static uint32_t f32_bits(float v)
{
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static float bits_f32(uint32_t u)
{
    float v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

int main(void)
{
    float x[64];
    float y[64];
    int i;
    int fail = 0;

    x[0] = bits_f32(0x80000000u); /* -0.0f: must survive as -0.0f */
    x[1] = bits_f32(0x80000001u); /* smallest negative subnormal -> +0.0f */
    x[2] = bits_f32(0x00000001u); /* smallest positive subnormal -> keep */
    x[3] = bits_f32(0x3f7fffffu); /* 1.0f - ulp -> keep */
    x[4] = 1.0f;
    x[5] = bits_f32(0x3f800001u); /* 1.0f + ulp -> 1.0f */
    x[6] = -123.5f;
    x[7] = 456.75f;
    for (i = 8; i < 64; ++i) {
        x[i] = (float)(i - 32) * 0.0625f;
    }

    clip0_1(x, y, 64);

    if (f32_bits(y[0]) != 0x80000000u) fail = 1;
    if (f32_bits(y[1]) != 0x00000000u) fail = 1;
    if (f32_bits(y[2]) != 0x00000001u) fail = 1;
    if (f32_bits(y[3]) != 0x3f7fffffu) fail = 1;
    if (f32_bits(y[4]) != 0x3f800000u) fail = 1;
    if (f32_bits(y[5]) != 0x3f800000u) fail = 1;
    if (f32_bits(y[6]) != 0x00000000u) fail = 1;
    if (f32_bits(y[7]) != 0x3f800000u) fail = 1;
    for (i = 8; i < 64; ++i) {
        float exp = x[i] < 0.0f ? 0.0f : (x[i] > 1.0f ? 1.0f : x[i]);
        if (f32_bits(y[i]) != f32_bits(exp)) {
            fail = 1;
        }
    }

    /* Empty input must not touch output. */
    {
        float guard = -7.25f;
        clip0_1(x, &guard, 0);
        if (f32_bits(guard) != f32_bits(-7.25f)) {
            fail = 1;
        }
    }

    printf("clip0_1(fp32, n=64): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
