/* ============================================================================
 * File: 29_ReedSolomon_decode.c
 * Description:
 *     RS(15, 11) syndrome check and single-symbol correction over GF(16).
 *     Syndromes S_r = sum_{j=0}^{14} code[j] * alpha^(j*(r+1)), r = 0..3.
 *     For a single error of magnitude e at location loc:
 *         S0 = e * alpha^loc, S1 = e * alpha^(2*loc) -> X = S1/S0 = alpha^loc,
 *         e = S0 / X, and S2 == S1 * X, S3 == S2 * X.
 *     Returns 0 if clean, 1 if single error corrected, -1 otherwise.
 * Revision:
 *     r0p0: Original reference with Y = syn[0] single-error bug and no selftest. 2026/10/04
 *     r0p1: Fix Y = gf16_div(syn[0], X), verify S2/S3 consistency, const tables & full selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

#define CW_RS_N 15

static const uint8_t gf16_exp[32] = {
    1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9,
    1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9, 1, 2
};

static const uint8_t gf16_log[16] = {
    255, 0, 1, 4, 2, 8, 5, 10, 3, 14, 9, 7, 6, 13, 11, 12
};

static uint8_t gf16_mul(uint8_t a, uint8_t b)
{
    if (!a || !b) {
        return 0;
    }
    return gf16_exp[gf16_log[a] + gf16_log[b]];
}

static uint8_t gf16_div(uint8_t a, uint8_t b)
{
    if (!a) {
        return 0;
    }
    return gf16_exp[(gf16_log[a] + 15 - gf16_log[b]) % 15];
}

int32_t ReedSolomon_decode(uint8_t *code)
{
    uint8_t syn[4];
    int i, j;
    int errors = 0;

    for (i = 0; i < 4; ++i) {
        uint8_t s = 0;
        uint8_t a = gf16_exp[i + 1];
        uint8_t x = 1;
        for (j = 0; j < CW_RS_N; ++j) {
            s ^= gf16_mul(code[j], x);
            x = gf16_mul(x, a);
        }
        syn[i] = s;
        if (s) {
            errors = 1;
        }
    }
    if (!errors) {
        return 0;
    }

    if (syn[0] && syn[1]) {
        uint8_t X = gf16_div(syn[1], syn[0]);
        uint8_t Y = gf16_div(syn[0], X);
        if (syn[2] == gf16_mul(syn[1], X) && syn[3] == gf16_mul(syn[2], X)) {
            int loc = -1;
            uint8_t p = 1;
            for (i = 0; i < CW_RS_N; ++i) {
                if (p == X) {
                    loc = i;
                    break;
                }
                p = gf16_mul(p, gf16_exp[1]);
            }
            if (loc >= 0) {
                code[loc] ^= Y;
                return 1;
            }
        }
    }
    return -1;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>
#include <string.h>

int main(void)
{
    /* Valid RS(15,11) codeword for msg = 1..11, parity = {8, 4, 6, 9}. */
    const uint8_t clean[CW_RS_N] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 8, 4, 6, 9};
    uint8_t buf[CW_RS_N];
    int pos;
    uint8_t err;
    int fail = 0;

    memcpy(buf, clean, CW_RS_N);
    if (ReedSolomon_decode(buf) != 0 || memcmp(buf, clean, CW_RS_N) != 0) {
        fail = 1;
    }

    /* Exhaustively test all 15 positions x 15 nonzero GF(16) error magnitudes. */
    for (pos = 0; pos < CW_RS_N; ++pos) {
        for (err = 1; err < 16; ++err) {
            memcpy(buf, clean, CW_RS_N);
            buf[pos] ^= err;
            if (ReedSolomon_decode(buf) != 1 || memcmp(buf, clean, CW_RS_N) != 0) {
                fail = 1;
            }
        }
    }

    /* Double-symbol error must be detected as uncorrectable (-1). */
    memcpy(buf, clean, CW_RS_N);
    buf[2] ^= 5;
    buf[9] ^= 11;
    if (ReedSolomon_decode(buf) != -1) {
        fail = 1;
    }

    printf("ReedSolomon_decode(GF16, all 225 single errors + double): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
