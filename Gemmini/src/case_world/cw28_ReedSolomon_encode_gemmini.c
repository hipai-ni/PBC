#include "gemmini_bench.h"

extern void ReedSolomon_encode(const uint8_t *msg, uint8_t *code);

static uint8_t gf16_product(uint8_t a, uint8_t b)
{
    uint8_t product = 0;
    while (b != 0) {
        if (b & 1u)
            product ^= a;
        b >>= 1;
        a <<= 1;
        if (a & 16u)
            a ^= 0x13u;
    }
    return product;
}

int main(void)
{
    enum { MESSAGE_SYMBOLS = 11, CODE_SYMBOLS = 15 };
    static const uint8_t message[MESSAGE_SYMBOLS] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    static const uint8_t expected[CODE_SYMBOLS] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 8, 4, 6, 9};
    uint8_t code[CODE_SYMBOLS] = {0};
    uint64_t cycle_start = gemmini_rdcycle();
    uint64_t inst_start = gemmini_rdinstret();
    ReedSolomon_encode(message, code);
    uint64_t instret = gemmini_rdinstret() - inst_start;
    uint64_t cycles = gemmini_rdcycle() - cycle_start;

    int mismatch = 0;
    for (int i = 0; i < CODE_SYMBOLS; ++i)
        mismatch += code[i] != expected[i];
    if (mismatch == 0) {
        /* Evaluate the four roots using polynomial arithmetic over GF(16). */
        uint8_t root = 1;
        for (int i = 0; i < CODE_SYMBOLS - MESSAGE_SYMBOLS; ++i) {
            root = gf16_product(root, 2);
            uint8_t syndrome = 0;
            for (int j = CODE_SYMBOLS - 1; j >= 0; --j)
                syndrome = gf16_product(syndrome, root) ^ code[j];
            mismatch += syndrome != 0;
        }
    }

    return gemmini_emit_report("cw28_ReedSolomon_encode", "rocket_scalar", "GF(16) RS(15,11), 1 codeword",
                               "symbol", MESSAGE_SYMBOLS, cycles, instret, cycles, instret, mismatch, 0, 0,
                               "direct ReedSolomon_encode call; exact systematic codeword and syndromes");
}
