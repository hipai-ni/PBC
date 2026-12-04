/* ============================================================================
 * File: 32_Huffman_encode.c
 * Description:
 *     Canonical-free integer Huffman encoder over 8-bit symbols (0..255).
 *     Builds Huffman tree, assigns codes/lengths, packs bitstream MSB-first into bitbuf.
 *     Returns root node index (>= 0), or -1 on bitbuf overflow.
 * Revision:
 *     r0p0: Integer reference without selftest. 2026/10/04
 *     r0p1: Standalone clean C with self-contained HuffNode & round-trip selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>
#include <string.h>

typedef struct HuffNode {
    int32_t sym;
    int32_t freq;
    int32_t left;
    int32_t right;
} HuffNode;

static void huff_build_codes(const HuffNode *nodes, int32_t idx, uint32_t code, int32_t len,
                             uint32_t *codes, int32_t *clen)
{
    if (nodes[idx].left < 0 && nodes[idx].right < 0) {
        if (nodes[idx].sym >= 0) {
            codes[nodes[idx].sym] = code;
            clen[nodes[idx].sym] = len ? len : 1;
        }
        return;
    }
    if (nodes[idx].left >= 0) {
        huff_build_codes(nodes, nodes[idx].left, code << 1, len + 1, codes, clen);
    }
    if (nodes[idx].right >= 0) {
        huff_build_codes(nodes, nodes[idx].right, (code << 1) | 1u, len + 1, codes, clen);
    }
}

int32_t Huffman_encode(const uint8_t *in, int32_t n, uint8_t *bitbuf, int32_t bitbuf_cap,
                       uint32_t *codes, int32_t *clen, int32_t *nbits_out,
                       HuffNode *nodes_out, int32_t *nnodes_out)
{
    int32_t freq[256];
    HuffNode nodes[512];
    int32_t active[256];
    int32_t i, nn = 0, an = 0;
    int32_t root;

    memset(freq, 0, sizeof(freq));
    for (i = 0; i < n; ++i) {
        freq[in[i]]++;
    }

    for (i = 0; i < 256; ++i) {
        if (freq[i] > 0) {
            nodes[nn].sym = i;
            nodes[nn].freq = freq[i];
            nodes[nn].left = -1;
            nodes[nn].right = -1;
            active[an++] = nn++;
        }
    }
    if (an == 0) {
        *nbits_out = 0;
        if (nnodes_out) *nnodes_out = 0;
        return 0;
    }

    while (an > 1) {
        int32_t ia = 0, ib = 1, t;
        for (i = 1; i < an; ++i) {
            if (nodes[active[i]].freq < nodes[active[ia]].freq) ia = i;
        }
        t = active[0]; active[0] = active[ia]; active[ia] = t;
        ib = 1;
        for (i = 2; i < an; ++i) {
            if (nodes[active[i]].freq < nodes[active[ib]].freq) ib = i;
        }
        t = active[1]; active[1] = active[ib]; active[ib] = t;
        {
            int32_t a = active[0];
            int32_t b = active[1];
            nodes[nn].sym = -1;
            nodes[nn].freq = nodes[a].freq + nodes[b].freq;
            nodes[nn].left = a;
            nodes[nn].right = b;
            active[0] = nn++;
            active[1] = active[an - 1];
            an--;
        }
    }
    root = active[0];

    memset(codes, 0, 256 * sizeof(uint32_t));
    memset(clen, 0, 256 * sizeof(int32_t));
    huff_build_codes(nodes, root, 0, 0, codes, clen);

    {
        int32_t bitpos = 0;
        memset(bitbuf, 0, (size_t)bitbuf_cap);
        for (i = 0; i < n; ++i) {
            uint8_t s = in[i];
            int32_t L = clen[s];
            uint32_t c = codes[s];
            int32_t b;
            for (b = L - 1; b >= 0; --b) {
                int32_t byte = bitpos / 8;
                int32_t bit = 7 - (bitpos % 8);
                if (byte >= bitbuf_cap) {
                    return -1;
                }
                if ((c >> b) & 1u) {
                    bitbuf[byte] |= (uint8_t)(1u << bit);
                }
                bitpos++;
            }
        }
        *nbits_out = bitpos;
    }
    if (nodes_out && nnodes_out) {
        memcpy(nodes_out, nodes, (size_t)nn * sizeof(HuffNode));
        *nnodes_out = nn;
    }
    return root;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>

int main(void)
{
    const uint8_t msg[] = "aaabbbccccdddeeffg";
    const int32_t n = (int32_t)(sizeof(msg) - 1);
    uint8_t bitbuf[32];
    uint32_t codes[256];
    int32_t clen[256];
    HuffNode nodes[512];
    int32_t nbits = 0, nnodes = 0, root;
    int32_t bitpos = 0, out_n = 0;
    uint8_t decoded[32];
    int fail = 0;

    root = Huffman_encode(msg, n, bitbuf, 32, codes, clen, &nbits, nodes, &nnodes);
    if (root < 0 || nbits <= 0 || nbits >= n * 8) fail = 1;

    /* Walk encoded bitstream back through tree to verify lossless round-trip. */
    while (!fail && bitpos < nbits && out_n < 32) {
        int32_t idx = root;
        while (nodes[idx].left >= 0 || nodes[idx].right >= 0) {
            int32_t bitv = (bitbuf[bitpos / 8] >> (7 - (bitpos % 8))) & 1;
            bitpos++;
            idx = bitv ? nodes[idx].right : nodes[idx].left;
        }
        decoded[out_n++] = (uint8_t)nodes[idx].sym;
    }
    if (out_n != n || memcmp(decoded, msg, (size_t)n) != 0) fail = 1;

    printf("Huffman_encode(int32, n=%d -> %d bits): %s\n", n, nbits, fail ? "FAIL" : "PASS");
    return fail;
}
#endif
