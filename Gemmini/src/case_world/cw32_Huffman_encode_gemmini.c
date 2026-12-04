#include "gemmini_bench.h"

typedef struct HuffNode {
    int32_t sym;
    int32_t freq;
    int32_t left;
    int32_t right;
} HuffNode;

extern int32_t Huffman_encode(const uint8_t *in, int32_t n, uint8_t *bitbuf, int32_t bitbuf_cap,
                              uint32_t *codes, int32_t *clen, int32_t *nbits_out,
                              HuffNode *nodes_out, int32_t *nnodes_out);

static uint8_t output[32];
static uint32_t codes[256];
static int32_t lengths[256];
static HuffNode nodes[512];

int main(void)
{
    static const uint8_t input[] = "aaabbbccccdddeeffg";
    enum { N = sizeof(input) - 1, EXPECTED_BITS = 50 };
    /* Frequency merges: (g,e), (f,a), ((g,e),d), (b,c), then the upper two levels. */
    static const uint32_t expected_codes[] = {5, 0, 1, 7, 13, 4, 12};
    static const int32_t expected_lengths[] = {3, 2, 2, 3, 4, 3, 4};
    static const uint8_t expected_bits[sizeof(output)] = {0xb6, 0x80, 0xab, 0xff, 0xdd, 0x93, 0x00};
    static const HuffNode expected_nodes[] = {
        {'a', 3, -1, -1}, {'b', 3, -1, -1}, {'c', 4, -1, -1}, {'d', 3, -1, -1},
        {'e', 2, -1, -1}, {'f', 2, -1, -1}, {'g', 1, -1, -1},
        {-1, 3, 6, 4}, {-1, 5, 5, 0}, {-1, 6, 7, 3}, {-1, 7, 1, 2}, {-1, 11, 8, 9}, {-1, 18, 10, 11},
    };
    enum { EXPECTED_NODES = sizeof(expected_nodes) / sizeof(expected_nodes[0]) };
    int32_t bit_count = -1, node_count = -1;
    uint64_t cycle_start = gemmini_rdcycle();
    uint64_t inst_start = gemmini_rdinstret();
    int32_t root = Huffman_encode(input, N, output, sizeof(output), codes, lengths, &bit_count, nodes, &node_count);
    uint64_t instret = gemmini_rdinstret() - inst_start;
    uint64_t cycles = gemmini_rdcycle() - cycle_start;

    int mismatch = (root != EXPECTED_NODES - 1) + (bit_count != EXPECTED_BITS) + (node_count != EXPECTED_NODES);
    for (int i = 0; i < (int)sizeof(output); ++i)
        mismatch += output[i] != expected_bits[i];
    for (int i = 0; i < 256; ++i) {
        int present = i >= 'a' && i <= 'g';
        mismatch += codes[i] != (present ? expected_codes[i - 'a'] : 0);
        mismatch += lengths[i] != (present ? expected_lengths[i - 'a'] : 0);
    }
    for (int i = 0; i < EXPECTED_NODES; ++i) {
        mismatch += nodes[i].sym != expected_nodes[i].sym;
        mismatch += nodes[i].freq != expected_nodes[i].freq;
        mismatch += nodes[i].left != expected_nodes[i].left;
        mismatch += nodes[i].right != expected_nodes[i].right;
    }

    return gemmini_emit_report("cw32_Huffman_encode", "rocket_scalar", "18 input symbols, 7 distinct, 50 output bits",
                               "symbol", N, cycles, instret, cycles, instret, mismatch, 0, 0,
                               "direct Huffman_encode call; exact tree, codebook and MSB-first bitstream");
}
