#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * AH26: FP32 KV-Cache GQA Decode Attention
 * Layout:
 *   Q, O      : [B, H_q, Dh]  (equivalently [B, H_kv, G, Dh], where G = H_q / H_kv)
 *   K_cache   : [B, H_kv, KV_max, Dh]
 *   V_cache   : [B, H_kv, KV_max, Dh]
 * Attends over valid_kv = kv_len + 1 cached tokens (positions 0..kv_len).
 */
int kvcache_attn_gqa_fp32(const float *Q, const float *K_cache,
                          const float *V_cache, float *O, int B, int H_q,
                          int H_kv, int KV_max, int kv_len, int Dh,
                          float scale)
{
    if (!Q || !K_cache || !V_cache || !O || B <= 0 || H_q <= 0 || H_kv <= 0 ||
        (H_q % H_kv) != 0 || KV_max <= 0 || kv_len < 0 || kv_len >= KV_max ||
        Dh <= 0) {
        return 1;
    }
    const int G = H_q / H_kv;
    const int valid_kv = kv_len + 1;
    float *scores = (float *)malloc((size_t)valid_kv * sizeof(float));
    if (!scores)
        return 2;

    for (int b = 0; b < B; ++b) {
        for (int hkv = 0; hkv < H_kv; ++hkv) {
            const float *Kb = K_cache + ((size_t)b * H_kv + hkv) * KV_max * Dh;
            const float *Vb = V_cache + ((size_t)b * H_kv + hkv) * KV_max * Dh;
            for (int g = 0; g < G; ++g) {
                const int hq = hkv * G + g;
                const float *q = Q + ((size_t)b * H_q + hq) * Dh;
                float *o = O + ((size_t)b * H_q + hq) * Dh;

                float mx = -1e30f;
                for (int t = 0; t < valid_kv; ++t) {
                    const float *kt = Kb + (size_t)t * Dh;
                    float dot = 0.0f;
                    for (int d = 0; d < Dh; ++d)
                        dot += q[d] * kt[d];
                    float s = dot * scale;
                    scores[t] = s;
                    if (s > mx)
                        mx = s;
                }

                float sm = 0.0f;
                for (int t = 0; t < valid_kv; ++t) {
                    float e = expf(scores[t] - mx);
                    scores[t] = e;
                    sm += e;
                }
                float inv = 1.0f / sm;
                for (int t = 0; t < valid_kv; ++t)
                    scores[t] *= inv;

                for (int d = 0; d < Dh; ++d) {
                    float acc = 0.0f;
                    for (int t = 0; t < valid_kv; ++t)
                        acc += scores[t] * Vb[(size_t)t * Dh + d];
                    o[d] = acc;
                }
            }
        }
    }

    free(scores);
    return 0;
}

#ifndef AIHOT_NO_MAIN
int main(void)
{
    const int B = 2, H_q = 4, H_kv = 2, KV_max = 16, kv_len = 15, Dh = 16;
    const size_t q_n = (size_t)B * H_q * Dh;
    const size_t kv_n = (size_t)B * H_kv * KV_max * Dh;

    float *Q = (float *)malloc(q_n * sizeof(float));
    float *K = (float *)malloc(kv_n * sizeof(float));
    float *V = (float *)malloc(kv_n * sizeof(float));
    float *O = (float *)malloc(q_n * sizeof(float));

    for (size_t i = 0; i < q_n; ++i)
        Q[i] = (float)(((int)(i * 7 + 3) % 13) - 6) * 0.1f;
    for (size_t i = 0; i < kv_n; ++i) {
        K[i] = (float)(((int)(i * 11 + 5) % 13) - 6) * 0.1f;
        V[i] = (float)(((int)(i * 13 + 1) % 13) - 6) * 0.1f;
    }

    const float scale = 1.0f / sqrtf((float)Dh);
    int rc = kvcache_attn_gqa_fp32(Q, K, V, O, B, H_q, H_kv, KV_max, kv_len, Dh, scale);

    /* Verify finite & non-zero output */
    int bad = 0;
    double checksum = 0.0;
    for (size_t i = 0; i < q_n; ++i) {
        if (!isfinite(O[i]))
            ++bad;
        checksum += fabs((double)O[i]);
    }

    free(Q); free(K); free(V); free(O);
    if (rc != 0 || bad != 0 || checksum <= 0.0) {
        printf("FAIL ah26_kvcache_attn rc=%d bad=%d\n", rc, bad);
        return 1;
    }
    printf("PASS ah26_kvcache_attn_fp32 checksum=%.6f\n", checksum);
    return 0;
}
#endif
