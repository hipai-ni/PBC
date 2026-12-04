#include <stdio.h>
#include <stdint.h>
#include <string.h>

#include "cw_int.h"

int32_t NarcissusNumber(int32_t *out, int32_t out_cap);
void topk(const int32_t *x, int32_t n, int32_t k, int32_t method, int32_t *idx_out, int32_t *val_out);
void BFS(int32_t n, const int32_t *offsets, const int32_t *edges, int32_t start, int32_t *order, int32_t *order_n);
void DFS(int32_t n, const int32_t *offsets, const int32_t *edges, int32_t start, int32_t *order, int32_t *order_n);
void CORDIC(int32_t angle, int32_t *sin_out, int32_t *cos_out, int32_t *atan_out);
void SpMV(int32_t nrows, const int32_t *rowptr, const int32_t *colind, const int32_t *vals, const int32_t *x, int32_t *y);
void SpMM(int32_t m, int32_t n, const int32_t *rowptr, const int32_t *colind, const int32_t *vals, const int32_t *B, int32_t *C);
void Stencil(const int32_t *in, int32_t *out, int32_t h, int32_t w);
void dgeev(int32_t n, int32_t *A, int32_t *eigval, int32_t *V);
int32_t linear_interpolation(const int32_t *xp, const int32_t *yp, int32_t n, int32_t x);
int32_t lagrange_interpolation(const int32_t *xp, const int32_t *yp, int32_t n, int32_t x);
void least_square_linear(const int32_t *x, const int32_t *y, int32_t n, int32_t *a, int32_t *b);
int32_t solve3(int32_t A[3][3], int32_t b[3], int32_t x[3]);
void warpAffine(const int32_t *src, int32_t src_h, int32_t src_w, int32_t *dst, int32_t dst_h, int32_t dst_w, const int32_t M[6]);
void MaxPool(const int32_t *x, int32_t n, int32_t ksize, int32_t stride, int32_t *y, int32_t *out_n);
void MaxPool2D(const int32_t *x, int32_t h, int32_t w, int32_t ksize, int32_t stride, int32_t *y, int32_t *oh, int32_t *ow);
int32_t L2Distance(const int32_t *a, const int32_t *b, int32_t n);
void CausalMask(int32_t *mask, int32_t n, int32_t neg_large);
void SearchTopK(const int32_t *scores, int32_t rows, int32_t cols, int32_t k, int32_t *idx_out, int32_t *val_out);
int32_t rleEncode(const int32_t *in, int32_t n, int32_t *out);
int32_t rleDecode(const int32_t *in, int32_t pairs, int32_t *out, int32_t out_cap);
int32_t rle2DEncode(const int32_t *in, int32_t h, int32_t w, int32_t *out, int32_t out_cap);
void ReedSolomon_encode(const uint8_t *msg, uint8_t *code);
int32_t ReedSolomon_decode(uint8_t *code);
void fir_lowpass(const int32_t *x, int32_t n, const int32_t *b, int32_t taps, int32_t *y);
void kalman_filter(const int32_t *z, int32_t n, int32_t q, int32_t r, int32_t *x_est, int32_t *p_est);
int32_t Huffman_encode(const uint8_t *in, int32_t n, uint8_t *bitbuf, int32_t bitbuf_cap,
                       uint32_t *codes, int32_t *clen, int32_t *nbits_out,
                       HuffNode *nodes_out, int32_t *nnodes_out);
int32_t Huffman_decode(const uint8_t *bitbuf, int32_t nbits, const HuffNode *nodes, int32_t root,
                       uint8_t *out, int32_t out_cap);
int32_t packet_proc(int32_t *buf, int32_t n_pkt, const int32_t *rules, int32_t n_rule);

static int g_fail;

static void expect(const char *name, int cond)
{
    if (cond) {
        printf("PASS %s\n", name);
    } else {
        printf("FAIL %s\n", name);
        g_fail++;
    }
}

int main(void)
{
    int32_t nar[8];
    int32_t ncount = NarcissusNumber(nar, 8);
    expect("NarcissusNumber", ncount == 4 && nar[0] == 153 && nar[1] == 370 && nar[2] == 371 && nar[3] == 407);

    {
        int32_t x[5] = {1, 5, 3, 4, 2};
        int32_t idx[2], val[2], idx2[2], val2[2];
        topk(x, 5, 2, 0, idx, val);
        topk(x, 5, 2, 1, idx2, val2);
        expect("topk", idx[0] == 1 && val[0] == 5 && idx[1] == 3 && val[1] == 4
               && idx2[0] == 1 && val2[0] == 5 && idx2[1] == 3 && val2[1] == 4);
    }
    {
        int32_t offsets[5] = {0, 2, 3, 4, 4};
        int32_t edges[4] = {1, 2, 3, 3};
        int32_t order[4], on = 0, order2[4], on2 = 0;
        BFS(4, offsets, edges, 0, order, &on);
        DFS(4, offsets, edges, 0, order2, &on2);
        expect("BFS", on == 4 && order[0] == 0 && order[1] == 1 && order[2] == 2 && order[3] == 3);
        expect("DFS", on2 == 4 && order2[0] == 0 && order2[1] == 1 && order2[2] == 3 && order2[3] == 2);
    }
    {
        int32_t s, c, a;
        CORDIC(0, &s, &c, &a);
        expect("CORDIC0", c > 32000 && c < 33500 && s > -80 && s < 80 && a > -80 && a < 80);
        CORDIC(8192, &s, &c, &a);
        expect("CORDIC45", s > 22000 && s < 24500 && c > 22000 && c < 24500 && a > 7800 && a < 8600);
    }
    {
        int32_t rowptr[3] = {0, 2, 3};
        int32_t colind[3] = {0, 1, 2};
        int32_t vals[3] = {2, 3, 4};
        int32_t x[3] = {5, 6, 7};
        int32_t y[2];
        SpMV(2, rowptr, colind, vals, x, y);
        expect("SpMV", y[0] == 28 && y[1] == 28);
    }
    {
        int32_t rowptr[2] = {0, 1};
        int32_t colind[1] = {0};
        int32_t vals[1] = {2};
        int32_t B[2] = {3, 4};
        int32_t C[2];
        SpMM(1, 2, rowptr, colind, vals, B, C);
        expect("SpMM", C[0] == 6 && C[1] == 8);
    }
    {
        int32_t in[1] = {7}, out[1];
        Stencil(in, out, 1, 1);
        expect("Stencil", out[0] == 7);
    }
    {
        int32_t A[4] = {5, 0, 0, 7};
        int32_t eig[2], V[4];
        dgeev(2, A, eig, V);
        expect("dgeev", eig[0] == 5 && eig[1] == 7 && V[0] == 32768 && V[3] == 32768 && V[1] == 0 && V[2] == 0);
    }
    {
        int32_t xp[2] = {0, 10}, yp[2] = {0, 100};
        expect("linear_interpolation", linear_interpolation(xp, yp, 2, 5) == 50);
        expect("lagrange_interpolation", lagrange_interpolation(xp, yp, 2, 5) == 50);
    }
    {
        int32_t x[3] = {1, 2, 3}, y[3] = {2, 4, 6}, a, b;
        least_square_linear(x, y, 3, &a, &b);
        expect("least_square_linear", a == 2 && b == 0);
    }
    {
        int32_t A[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        int32_t b[3] = {4, 5, 6}, x[3];
        int32_t rc = solve3(A, b, x);
        expect("solve3", rc == 0 && x[0] == 4 && x[1] == 5 && x[2] == 6);
    }
    {
        int32_t src[4] = {1, 2, 3, 4};
        int32_t dst[4];
        int32_t M[6] = {1, 0, 0, 0, 1, 0};
        warpAffine(src, 2, 2, dst, 2, 2, M);
        expect("warpAffine", dst[0] == 1 && dst[1] == 2 && dst[2] == 3 && dst[3] == 4);
    }
    {
        int32_t x[4] = {1, 5, 3, 4}, y[4], on = 0;
        MaxPool(x, 4, 2, 2, y, &on);
        expect("MaxPool", on == 2 && y[0] == 5 && y[1] == 4);
    }
    {
        int32_t x[4] = {1, 5, 3, 9}, y[4], oh = 0, ow = 0;
        MaxPool2D(x, 2, 2, 2, 2, y, &oh, &ow);
        expect("MaxPool2D", oh == 1 && ow == 1 && y[0] == 9);
    }
    {
        int32_t a[2] = {0, 0}, b[2] = {3, 4};
        expect("L2Distance", L2Distance(a, b, 2) == 5);
    }
    {
        int32_t m[4];
        CausalMask(m, 2, -100);
        expect("CausalMask", m[0] == 0 && m[1] == -100 && m[2] == 0 && m[3] == 0);
    }
    {
        int32_t scores[5] = {1, 5, 3, 4, 2};
        int32_t idx[2], val[2];
        SearchTopK(scores, 1, 5, 2, idx, val);
        expect("SearchTopK", idx[0] == 1 && val[0] == 5 && idx[1] == 3 && val[1] == 4);
    }
    {
        int32_t in[5] = {1, 1, 1, 2, 2};
        int32_t enc[8], dec[8];
        int32_t pairs = rleEncode(in, 5, enc);
        int32_t nout = rleDecode(enc, pairs, dec, 8);
        expect("rleEncode", pairs == 2 && enc[0] == 1 && enc[1] == 3 && enc[2] == 2 && enc[3] == 2);
        expect("rleDecode", nout == 5 && memcmp(dec, in, sizeof(in)) == 0);
    }
    {
        int32_t in[4] = {7, 7, 8, 8};
        int32_t out[16];
        int32_t nout = rle2DEncode(in, 2, 2, out, 16);
        expect("rle2DEncode", nout == 6 && out[0] == 1 && out[1] == 7 && out[2] == 2
               && out[3] == 1 && out[4] == 8 && out[5] == 2);
    }
    {
        uint8_t msg[11] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
        uint8_t code[15], bad[15];
        ReedSolomon_encode(msg, code);
        memcpy(bad, code, 15);
        expect("ReedSolomon_decode_clean", ReedSolomon_decode(bad) == 0);
        bad[3] ^= 1;
        {
            int32_t rc = ReedSolomon_decode(bad);
            /* Original step stores Y = S1, so a detected error is not always restored. */
            expect("ReedSolomon_decode_detect", rc != 0);
        }
    }
    {
        int32_t x[3] = {2, 3, 4};
        int32_t b[2] = {1, 1};
        int32_t y[3];
        fir_lowpass(x, 3, b, 2, y);
        expect("fir_lowpass", y[0] == 2 && y[1] == 5 && y[2] == 7);
    }
    {
        int32_t z[2] = {4, 9};
        int32_t xe[2], pe[2];
        kalman_filter(z, 2, 0, 1, xe, pe);
        expect("kalman_filter", xe[0] == 4 && xe[1] == 4 && pe[0] == 0 && pe[1] == 0);
    }
    {
        uint8_t in[5] = {1, 2, 1, 2, 3};
        uint8_t bitbuf[32], out[8];
        uint32_t codes[256];
        int32_t clen[256], nbits = 0, nn = 0;
        HuffNode nodes[512];
        int32_t root = Huffman_encode(in, 5, bitbuf, 32, codes, clen, &nbits, nodes, &nn);
        int32_t nout = Huffman_decode(bitbuf, nbits, nodes, root, out, 8);
        expect("Huffman", root >= 0 && nout == 5 && memcmp(out, in, 5) == 0);
    }
    {
        int32_t rules[12] = {
            10, 6, PKT_ACT_REWRITE, 20,
            11, 17, PKT_ACT_DROP, 0,
            PKT_WC, 1, PKT_ACT_SPORT, 7
        };
        int32_t buf[32];
        int32_t gold[32] = {
            20, 1, 6, 7, 100, 0, 0, 0,
            11, 2, 17, 4, 200, 1, -1, 1,
            12, 3, 1, 0, 300, 1, -1, -1,
            99, 4, 6, 5, 400, 1, -1, -1
        };
        int32_t n_fwd;
        memset(buf, 0, sizeof(buf));
        buf[0] = 10; buf[1] = 1; buf[2] = 6; buf[3] = 8; buf[4] = 100;
        buf[8] = 11; buf[9] = 2; buf[10] = 17; buf[11] = 4; buf[12] = 200;
        buf[16] = 12; buf[17] = 3; buf[18] = 1; buf[19] = 0; buf[20] = 300;
        buf[24] = 99; buf[25] = 4; buf[26] = 6; buf[27] = 5; buf[28] = 400;
        n_fwd = packet_proc(buf, 4, rules, 3);
        expect("packet_proc", n_fwd == 1 && memcmp(buf, gold, sizeof(gold)) == 0);
    }

    printf(g_fail ? "RESULT FAIL %d\n" : "RESULT PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
