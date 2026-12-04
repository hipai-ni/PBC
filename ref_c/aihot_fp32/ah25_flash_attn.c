#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * AH25: Standard FP32 FlashAttention (Tiled Online Softmax, non-materialized SxS)
 * Layout: Q, K, V, O are [B, H, S, Dh] contiguous row-major FP32 tensors.
 */
int flash_attn_fp32(const float *Q, const float *K, const float *V, float *O,
                    int B, int H, int S, int Dh, float scale, int causal)
{
    const int Bc = 32;
    if (!Q || !K || !V || !O || B <= 0 || H <= 0 || S <= 0 || Dh <= 0)
        return 1;

    float *scores = (float *)malloc((size_t)Bc * sizeof(float));
    float *acc = (float *)malloc((size_t)Dh * sizeof(float));
    if (!scores || !acc) {
        free(scores);
        free(acc);
        return 2;
    }

    const size_t head_stride = (size_t)S * (size_t)Dh;
    for (int bh = 0; bh < B * H; ++bh) {
        const float *Qh = Q + (size_t)bh * head_stride;
        const float *Kh = K + (size_t)bh * head_stride;
        const float *Vh = V + (size_t)bh * head_stride;
        float *Oh = O + (size_t)bh * head_stride;

        for (int i = 0; i < S; ++i) {
            const float *qi = Qh + (size_t)i * (size_t)Dh;
            float m_i = -1e30f;
            float l_i = 0.0f;
            for (int d = 0; d < Dh; ++d)
                acc[d] = 0.0f;

            const int j_limit = causal ? (i + 1) : S;
            for (int j0 = 0; j0 < j_limit; j0 += Bc) {
                int j_end = j0 + Bc;
                if (j_end > j_limit)
                    j_end = j_limit;
                int blk_len = j_end - j0;

                float m_blk = -1e30f;
                for (int jj = 0; jj < blk_len; ++jj) {
                    const float *kj = Kh + (size_t)(j0 + jj) * (size_t)Dh;
                    float dot = 0.0f;
                    for (int d = 0; d < Dh; ++d)
                        dot += qi[d] * kj[d];
                    float s = dot * scale;
                    scores[jj] = s;
                    if (s > m_blk)
                        m_blk = s;
                }

                float m_new = (m_blk > m_i) ? m_blk : m_i;
                float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                float l_blk = 0.0f;
                for (int jj = 0; jj < blk_len; ++jj) {
                    float p = expf(scores[jj] - m_new);
                    scores[jj] = p;
                    l_blk += p;
                }

                for (int d = 0; d < Dh; ++d) {
                    float v_acc = acc[d] * alpha;
                    for (int jj = 0; jj < blk_len; ++jj) {
                        const float *vj = Vh + (size_t)(j0 + jj) * (size_t)Dh;
                        v_acc += scores[jj] * vj[d];
                    }
                    acc[d] = v_acc;
                }
                l_i = l_i * alpha + l_blk;
                m_i = m_new;
            }

            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            float *oi = Oh + (size_t)i * (size_t)Dh;
            for (int d = 0; d < Dh; ++d)
                oi[d] = acc[d] * inv_l;
        }
    }

    free(scores);
    free(acc);
    return 0;
}

#ifndef AIHOT_NO_MAIN
int main(void)
{
    const int B = 1, H = 2, S = 16, Dh = 16;
    const size_t n = (size_t)B * H * S * Dh;
    float *Q = (float *)malloc(n * sizeof(float));
    float *K = (float *)malloc(n * sizeof(float));
    float *V = (float *)malloc(n * sizeof(float));
    float *O = (float *)malloc(n * sizeof(float));
    float *O_ref = (float *)malloc(n * sizeof(float));

    for (size_t i = 0; i < n; ++i) {
        Q[i] = (float)(((int)(i * 7 + 3) % 13) - 6) * 0.1f;
        K[i] = (float)(((int)(i * 11 + 5) % 13) - 6) * 0.1f;
        V[i] = (float)(((int)(i * 13 + 1) % 13) - 6) * 0.1f;
    }

    const float scale = 1.0f / sqrtf((float)Dh);
    int rc = flash_attn_fp32(Q, K, V, O, B, H, S, Dh, scale, 0);

    /* Naive non-tiled reference check */
    float max_err = 0.0f;
    for (int bh = 0; bh < B * H; ++bh) {
        const float *Qh = Q + (size_t)bh * S * Dh;
        const float *Kh = K + (size_t)bh * S * Dh;
        const float *Vh = V + (size_t)bh * S * Dh;
        float *Oh = O_ref + (size_t)bh * S * Dh;
        for (int i = 0; i < S; ++i) {
            float sc[16], mx = -1e30f, sm = 0.0f;
            for (int j = 0; j < S; ++j) {
                float dot = 0.0f;
                for (int d = 0; d < Dh; ++d)
                    dot += Qh[i * Dh + d] * Kh[j * Dh + d];
                sc[j] = dot * scale;
                if (sc[j] > mx) mx = sc[j];
            }
            for (int j = 0; j < S; ++j) {
                sc[j] = expf(sc[j] - mx);
                sm += sc[j];
            }
            for (int d = 0; d < Dh; ++d) {
                float a = 0.0f;
                for (int j = 0; j < S; ++j)
                    a += (sc[j] / sm) * Vh[j * Dh + d];
                Oh[i * Dh + d] = a;
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        float err = fabsf(O[i] - O_ref[i]);
        if (err > max_err) max_err = err;
    }

    free(Q); free(K); free(V); free(O); free(O_ref);
    if (rc != 0 || max_err > 1e-5f) {
        printf("FAIL ah25_flash_attn rc=%d max_err=%.3e\n", rc, max_err);
        return 1;
    }
    printf("PASS ah25_flash_attn_fp32 max_err=%.3e\n", max_err);
    return 0;
}
#endif
