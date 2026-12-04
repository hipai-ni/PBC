#include "gemmini_bench.h"

typedef struct HuffNode {
    int32_t sym;
    int32_t freq;
    int32_t left;
    int32_t right;
} HuffNode;

extern int32_t Huffman_decode(const uint8_t *bitbuf, int32_t nbits, const HuffNode *nodes, int32_t root,
                              uint8_t *out, int32_t out_cap);

int main(void)
{
    enum { BITS = 9, ROOT = 4, CAPACITY = 8 };
    /* A=0, B=10, C=11; input bits are 0 10 11 0 0 10. */
    static const HuffNode nodes[] = {
        {'A', 5, -1, -1}, {'B', 2, -1, -1}, {'C', 1, -1, -1}, {-1, 3, 1, 2}, {-1, 8, 0, 3},
    };
    static const uint8_t input[] = {0x59, 0x00};
    static const uint8_t expected[] = "ABCAAB";
    enum { N = sizeof(expected) - 1 };
    uint8_t output[CAPACITY] = {0};
    uint64_t cycle_start = gemmini_rdcycle();
    uint64_t inst_start = gemmini_rdinstret();
    int32_t count = Huffman_decode(input, BITS, nodes, ROOT, output, CAPACITY);
    uint64_t instret = gemmini_rdinstret() - inst_start;
    uint64_t cycles = gemmini_rdcycle() - cycle_start;

    int mismatch = count != N;
    for (int i = 0; i < N; ++i)
        mismatch += output[i] != expected[i];
    for (int i = N; i < CAPACITY; ++i)
        mismatch += output[i] != 0;

    return gemmini_emit_report("cw33_Huffman_decode", "rocket_scalar", "9 input bits, 3 leaves, 6 output symbols",
                               "symbol", N, cycles, instret, cycles, instret, mismatch, 0, 0,
                               "direct Huffman_decode call; exact decoded sequence and unwritten tail");
}
