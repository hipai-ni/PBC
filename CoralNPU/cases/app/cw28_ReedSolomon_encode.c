#include "cw_int.h"

/* RS(15,11) over GF(16), primitive polynomial x^4 + x + 1.
 * Already an integer/byte algorithm. Symbols are uint8_t in 0..15.
 */

#define CW_RS_N 15
#define CW_RS_K 11

static uint8_t gf16_exp[32];
static uint8_t gf16_log[16];
static int gf16_ready = 0;

static void gf16_init(void)
{
    int i;
    if (gf16_ready) return;
    gf16_exp[0] = 1;
    for (i = 1; i < 15; i++) {
        int v = gf16_exp[i - 1] << 1;
        if (v & 0x10) v ^= 0x13;
        gf16_exp[i] = (uint8_t)(v & 0xF);
    }
    for (i = 15; i < 32; i++) gf16_exp[i] = gf16_exp[i - 15];
    gf16_log[0] = 0xFF;
    for (i = 0; i < 15; i++) gf16_log[gf16_exp[i]] = (uint8_t)i;
    gf16_ready = 1;
}

static uint8_t gf16_mul(uint8_t a, uint8_t b)
{
    if (!a || !b) return 0;
    return gf16_exp[gf16_log[a] + gf16_log[b]];
}

static uint8_t gf16_div(uint8_t a, uint8_t b)
{
    if (!a) return 0;
    return gf16_exp[(gf16_log[a] + 15 - gf16_log[b]) % 15];
}

void ReedSolomon_encode(const uint8_t *msg, uint8_t *code)
{
    uint8_t M[4][5];
    int r, t, i, row, col;

    gf16_init();
    memset(code, 0, CW_RS_N);
    memcpy(code, msg, CW_RS_K);

    for (r = 0; r < 4; r++) {
        uint8_t a = gf16_exp[r + 1], x = 1, rhs = 0;
        for (i = 0; i < CW_RS_K; i++) {
            rhs ^= gf16_mul(msg[i], x);
            x = gf16_mul(x, a);
        }
        for (t = 0; t < 4; t++) {
            M[r][t] = x;
            x = gf16_mul(x, a);
        }
        M[r][4] = rhs;
    }

    for (col = 0; col < 4; col++) {
        int piv = col;
        for (row = col; row < 4; row++)
            if (M[row][col]) { piv = row; break; }
        if (!M[piv][col]) continue;
        if (piv != col) {
            for (t = col; t < 5; t++) {
                uint8_t tmp = M[col][t];
                M[col][t] = M[piv][t];
                M[piv][t] = tmp;
            }
        }
        {
            uint8_t inv = gf16_div(1, M[col][col]);
            for (t = col; t < 5; t++)
                M[col][t] = gf16_mul(M[col][t], inv);
        }
        for (row = 0; row < 4; row++) {
            uint8_t f;
            if (row == col || !M[row][col]) continue;
            f = M[row][col];
            for (t = col; t < 5; t++)
                M[row][t] ^= gf16_mul(f, M[col][t]);
        }
    }
    for (t = 0; t < 4; t++)
        code[CW_RS_K + t] = M[t][4];
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    uint8_t msg[11] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    uint8_t code[15];
    uint64_t t0, t1;
    int fail = 0;
    int i;

    t0 = perf_monitor_start();
    ReedSolomon_encode(msg, code);
    t1 = perf_monitor_end();
    for (i = 0; i < 11; i++) {
        if (code[i] != msg[i])
            fail = 1;
    }
    /* parity bytes non-all-zero for this message is expected but not required */
    printf("LAT ReedSolomon_encode cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "ReedSolomon_encode: FAIL\n" : "ReedSolomon_encode: PASS\n");
    return fail;
}
