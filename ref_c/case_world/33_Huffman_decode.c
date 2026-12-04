/* ============================================================================
 * File: 33_Huffman_decode.c
 * Description:
 *     Huffman bitstream decoder over 8-bit symbols using integer tree array.
 *     Returns number of decoded symbols, or -1 if bitstream truncates mid-symbol.
 * Revision:
 *     r0p0: Integer reference without selftest. 2026/10/04
 *     r0p1: Standalone clean C with self-contained HuffNode & multi-symbol selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

typedef struct HuffNode {
    int32_t sym;
    int32_t freq;
    int32_t left;
    int32_t right;
} HuffNode;

int32_t Huffman_decode(const uint8_t *bitbuf, int32_t nbits, const HuffNode *nodes, int32_t root,
                       uint8_t *out, int32_t out_cap)
{
    int32_t bitpos = 0;
    int32_t o = 0;

    if (nbits < 0 || root < 0 || out_cap <= 0) {
        return (nbits == 0) ? 0 : -1;
    }
    while (bitpos < nbits && o < out_cap) {
        int32_t idx = root;
        if (nodes[idx].left < 0 && nodes[idx].right < 0) {
            /* Single-symbol degenerate tree consumes 1 bit per symbol. */
            bitpos++;
        } else {
            while (nodes[idx].left >= 0 || nodes[idx].right >= 0) {
                int32_t byte, bit, bitv;
                if (bitpos >= nbits) {
                    return -1;
                }
                byte = bitpos / 8;
                bit = 7 - (bitpos % 8);
                bitv = (bitbuf[byte] >> bit) & 1;
                bitpos++;
                idx = bitv ? nodes[idx].right : nodes[idx].left;
            }
        }
        out[o++] = (uint8_t)nodes[idx].sym;
    }
    return o;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>
#include <string.h>

int main(void)
{
    /* Tree: 'A' -> 0, 'B' -> 10, 'C' -> 11 */
    const HuffNode nodes[5] = {
        {'A', 5, -1, -1},
        {'B', 2, -1, -1},
        {'C', 1, -1, -1},
        {-1,  3,  1,  2},
        {-1,  8,  0,  3}
    };
    /* Message "ABCAAB" -> bits: 0 10 11 0 0 10 = 0101_1001 0(pad) = 0x59, 0x00 (9 bits). */
    const uint8_t bits[2] = {0x59u, 0x00u};
    uint8_t out[8];
    int32_t n;
    int fail = 0;

    n = Huffman_decode(bits, 9, nodes, 4, out, 8);
    if (n != 6 || memcmp(out, "ABCAAB", 6) != 0) fail = 1;

    /* Truncated mid-code (8 bits leaves dangling '1') must fail with -1. */
    if (Huffman_decode(bits, 8, nodes, 4, out, 8) != -1) fail = 1;

    printf("Huffman_decode(int32, 6 symbols + trunc): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
