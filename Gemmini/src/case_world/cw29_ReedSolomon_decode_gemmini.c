#include "gemmini_bench.h"

extern int32_t ReedSolomon_decode(uint8_t *code);

int main(void)
{
    enum { CODE_SYMBOLS = 15, ERROR_INDEX = 9, ERROR_VALUE = 11 };
    static const uint8_t expected[CODE_SYMBOLS] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 8, 4, 6, 9};
    uint8_t code[CODE_SYMBOLS];
    memcpy(code, expected, sizeof(code));
    code[ERROR_INDEX] ^= ERROR_VALUE;

    uint64_t cycle_start = gemmini_rdcycle();
    uint64_t inst_start = gemmini_rdinstret();
    int32_t corrected = ReedSolomon_decode(code);
    uint64_t instret = gemmini_rdinstret() - inst_start;
    uint64_t cycles = gemmini_rdcycle() - cycle_start;
    int mismatch = corrected != 1;
    for (int i = 0; i < CODE_SYMBOLS; ++i)
        mismatch += code[i] != expected[i];

    return gemmini_emit_report("cw29_ReedSolomon_decode", "rocket_scalar", "GF(16) RS(15,11), 1 symbol error",
                               "symbol", CODE_SYMBOLS, cycles, instret, cycles, instret, mismatch, 0, 0,
                               "direct ReedSolomon_decode call; exact recovered codeword and correction status");
}
