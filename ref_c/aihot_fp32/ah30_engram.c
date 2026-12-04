#include <stdint.h>
#include <stdio.h>

/* 整数 Engram，不是 float sigmoid 门控。
 * 词表是 2 的幂时，hash 用与掩码。否则余数 = n - q*词表，q 用恢复除法。ALU_DIV 齐了再改回。
 * z = (e*h) 算术右移 floor_log2(d)>>1，代替除以 sqrt(d)。ALU_FRSQRS 齐了再改回。
 * gate 是 {z, 0} 的两位 ah18 移位，Q16。z>0 时 gate=65536，z=0 时 32768，z<0 时按差距右移。
 * ALU_FEXPS / ALU_FDIVS 齐了再改回 sigmoid。
 * out = (gate * e) 算术右移 16，再加 h。
 */
static int32_t w_shift(int32_t gap)
{
    if (gap <= 0)
        return (int32_t)(1u << 16);
    if (gap >= 16)
        return 0;
    return (int32_t)((1u << 16) >> gap);
}

static int norm_shift(int32_t sum)
{
    uint32_t v;
    int s;

    if (sum <= 1)
        return 0;
    v = (uint32_t)sum;
    s = 0;
    while (v > 1) {
        v >>= 1;
        s++;
    }
    if (s <= 16)
        return 0;
    return s - 16;
}

static uint64_t udiv_sl(uint64_t n, uint64_t d)
{
    uint64_t q = 0;
    uint64_t r = 0;
    int i;

    if (d == 0)
        return 0;
    for (i = 63; i >= 0; i--) {
        r = (r << 1) | ((n >> i) & 1ull);
        if (r >= d) {
            r = r - d;
            q = q | (1ull << i);
        }
    }
    return q;
}

static uint32_t rem_sl(uint32_t n, uint32_t d)
{
    uint32_t q;

    if (d == 0)
        return 0;
    if ((d & (d - 1u)) == 0)
        return n & (d - 1u);
    q = (uint32_t)udiv_sl(n, d);
    return n - q * d;
}

static int sqrt_shift(int d)
{
    uint32_t v;
    int s = 0;

    if (d <= 1)
        return 0;
    v = (uint32_t)d;
    while (v > 1) {
        v >>= 1;
        s++;
    }
    return s >> 1;
}

static int32_t sigmoid_q(int32_t z)
{
    int32_t mx = (z > 0) ? z : 0;
    int32_t w0 = w_shift(mx - z);
    int32_t w1 = w_shift(mx);
    int sh = norm_shift(w0 + w1);
    return w0 >> sh;
}

void engram_i(const int32_t *hash_ids, const int32_t *emb, const int32_t *hidden, int32_t *out,
              int b, int l, int vocab, int d)
{
    int bi, li, di;
    int zsh = sqrt_shift(d);

    for (bi = 0; bi < b; bi++) {
        for (li = 0; li < l; li++) {
            uint32_t hid = rem_sl((uint32_t)hash_ids[bi * l + li], (uint32_t)vocab);
            for (di = 0; di < d; di++) {
                int32_t e = emb[hid * (uint32_t)d + (uint32_t)di];
                int32_t h = hidden[(bi * l + li) * d + di];
                int32_t z = (int32_t)(((int64_t)e * h) >> zsh);
                int32_t gate = sigmoid_q(z);
                out[(bi * l + li) * d + di] = (int32_t)(((int64_t)gate * e) >> 16) + h;
            }
        }
    }
}

int main(void)
{
    int32_t hash_a[1] = {1};
    int32_t emb_a[2] = {9, 2};
    int32_t hid_a[1] = {0};
    int32_t out_a[1];
    int32_t hash_b[1] = {0};
    int32_t emb_b[1] = {-4};
    int32_t hid_b[1] = {2};
    int32_t out_b[1];
    int32_t hash_c[1] = {11};
    int32_t emb_c[3] = {0, 0, 5};
    int32_t hid_c[1] = {0};
    int32_t out_c[1];

    engram_i(hash_a, emb_a, hid_a, out_a, 1, 1, 2, 1);
    if (out_a[0] != 1) {
        printf("FAIL ah30_engram half %d\n", out_a[0]);
        return 1;
    }
    engram_i(hash_b, emb_b, hid_b, out_b, 1, 1, 1, 1);
    if (out_b[0] != 1) {
        printf("FAIL ah30_engram neg %d\n", out_b[0]);
        return 1;
    }
    engram_i(hash_c, emb_c, hid_c, out_c, 1, 1, 3, 1);
    if (out_c[0] != 2) {
        printf("FAIL ah30_engram rem %d\n", out_c[0]);
        return 1;
    }
    printf("PASS ah30_engram\n");
    return 0;
}
