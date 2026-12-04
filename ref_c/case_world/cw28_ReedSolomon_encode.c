/* ============================================================================
 * File: cw28_ReedSolomon_encode.c
 * Description:
 *     Systematic RS(15, 11) encoder over GF(16) (primitive poly x^4 + x + 1 = 0x13).
 *     Symbols are uint8_t in 0..15. Produces code[0..14] = [msg[0..10] | parity[0..3]]
 *     such that syndromes S_r = sum_j code[j] * alpha^(j*r) == 0 for r = 1..4.
 * Revision:
 *     r0p0: Integer reference with mutable global GF tables and message-only selftest. 2026/10/04
 *     r0p1: Const GF(16) tables and full parity/syndrome verification selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>
#include <string.h>

#define CW_RS_N 15
#define CW_RS_K 11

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

void ReedSolomon_encode(const uint8_t *msg, uint8_t *code)
{
    uint8_t M[4][5];
    int r, t, i, row, col;

    memset(code, 0, CW_RS_N);
    memcpy(code, msg, CW_RS_K);

    for (r = 0; r < 4; ++r) {
        uint8_t a = gf16_exp[r + 1];
        uint8_t x = 1;
        uint8_t rhs = 0;
        for (i = 0; i < CW_RS_K; ++i) {
            rhs ^= gf16_mul(msg[i], x);
            x = gf16_mul(x, a);
        }
        for (t = 0; t < 4; ++t) {
            M[r][t] = x;
            x = gf16_mul(x, a);
        }
        M[r][4] = rhs;
    }

    for (col = 0; col < 4; ++col) {
        int piv = col;
        for (row = col; row < 4; ++row) {
            if (M[row][col]) {
                piv = row;
                break;
            }
        }
        if (!M[piv][col]) {
            continue;
        }
        if (piv != col) {
            for (t = col; t < 5; ++t) {
                uint8_t tmp = M[col][t];
                M[col][t] = M[piv][t];
                M[piv][t] = tmp;
            }
        }
        {
            uint8_t inv = gf16_div(1, M[col][col]);
            for (t = col; t < 5; ++t) {
                M[col][t] = gf16_mul(M[col][t], inv);
            }
        }
        for (row = 0; row < 4; ++row) {
            uint8_t f;
            if (row == col || !M[row][col]) {
                continue;
            }
            f = M[row][col];
            for (t = col; t < 5; ++t) {
                M[row][t] ^= gf16_mul(f, M[col][t]);
            }
        }
    }

    for (t = 0; t < 4; ++t) {
        code[CW_RS_K + t] = M[t][4];
    }
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    const uint8_t msg[CW_RS_K] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    const uint8_t exp_parity[4] = {8, 4, 6, 9};
    uint8_t code[CW_RS_N];
    int r, j;
    int fail = 0;

    ReedSolomon_encode(msg, code);
    for (j = 0; j < CW_RS_K; ++j) {
        if (code[j] != msg[j]) fail = 1;
    }
    for (j = 0; j < 4; ++j) {
        if (code[CW_RS_K + j] != exp_parity[j]) fail = 1;
    }
    /* Verify all 4 syndromes evaluate to 0 over GF(16). */
    for (r = 0; r < 4; ++r) {
        uint8_t s = 0, a = gf16_exp[r + 1], x = 1;
        for (j = 0; j < CW_RS_N; ++j) {
            s ^= gf16_mul(code[j], x);
            x = gf16_mul(x, a);
        }
        if (s != 0) fail = 1;
    }

    printf("ReedSolomon_encode(GF16 RS(15,11)): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
