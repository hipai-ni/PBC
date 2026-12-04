/* Same-source ref_c/aihot_fp32/ah25_flash_attn.c (-DAIHOT_NO_MAIN). */
#include <math.h>
#include <float.h>
#include "gemmini_bench.h"

extern int flash_attn_fp32(const float *Q, const float *K, const float *V, float *O,
                           int B, int H, int S, int Dh, float scale, int causal);

enum {
    BATCH = 1, HEADS = 2, SEQ = 16, DH = 16,
    ELEMENTS = BATCH * HEADS * SEQ * DH,
    /* Count QK^T and PV multiply-accumulates, excluding Softmax. */
    WORK_MAC = 2 * BATCH * HEADS * SEQ * SEQ * DH
};

static float query[ELEMENTS], key[ELEMENTS], value[ELEMENTS], output[ELEMENTS];
static double probabilities[BATCH * HEADS][SEQ][SEQ];

/* Independent, non-tiled reference: materialize the full attention matrix in
   double precision, with stable row-wise Softmax before the output multiply.
   The same Q and K are used in both fixtures, so the probabilities are reused. */
static void prepare_reference(float scale)
{
    for (int bh = 0; bh < BATCH * HEADS; ++bh) {
        const float *q = query + bh * SEQ * DH;
        const float *k = key + bh * SEQ * DH;
        for (int i = 0; i < SEQ; ++i) {
            double *p = probabilities[bh][i];
            double maximum = -DBL_MAX;
            for (int j = 0; j < SEQ; ++j) {
                double dot = 0.0;
                for (int d = 0; d < DH; ++d) {
                    dot += (double)q[i * DH + d] * k[j * DH + d];
                }
                p[j] = dot * scale;
                if (p[j] > maximum) {
                    maximum = p[j];
                }
            }
            double sum = 0.0;
            for (int j = 0; j < SEQ; ++j) {
                p[j] = exp(p[j] - maximum);
                sum += p[j];
            }
            for (int j = 0; j < SEQ; ++j) {
                p[j] /= sum;
            }
        }
    }
}

static int check_output(float *max_err, int *nan_or_inf)
{
    int mismatch = 0;
    for (int bh = 0; bh < BATCH * HEADS; ++bh) {
        const float *v = value + bh * SEQ * DH;
        const float *o = output + bh * SEQ * DH;
        for (int i = 0; i < SEQ; ++i) {
            for (int d = 0; d < DH; ++d) {
                double expected = 0.0;
                for (int j = 0; j < SEQ; ++j) {
                    expected += probabilities[bh][i][j] * v[j * DH + d];
                }
                mismatch += gemmini_check_f32(o[i * DH + d], (float)expected,
                                               1e-5f, max_err, nan_or_inf);
            }
        }
    }
    return mismatch;
}

static void reset_output(void)
{
    for (int i = 0; i < ELEMENTS; ++i) {
        output[i] = gemmini_u32_to_f32(0x7fc00000u);
    }
}

int main(void)
{
    /* Preserve the original C selftest inputs, including its constant V. */
    for (int i = 0; i < ELEMENTS; ++i) {
        query[i] = (float)((i * 7 + 3) % 13 - 6) * 0.1f;
        key[i] = (float)((i * 11 + 5) % 13 - 6) * 0.1f;
        value[i] = (float)((i * 13 + 1) % 13 - 6) * 0.1f;
    }
    reset_output();
    const float scale = 1.0f / sqrtf((float)DH);

    const uint64_t t0 = gemmini_rdcycle();
    const uint64_t i0 = gemmini_rdinstret();
    int rc = flash_attn_fp32(query, key, value, output, BATCH, HEADS, SEQ, DH, scale, 0);
    const uint64_t i1 = gemmini_rdinstret();
    const uint64_t t1 = gemmini_rdcycle();

    int mismatch = rc != 0, nan_or_inf = 0;
    float max_err = 0.0f;
    prepare_reference(scale);
    mismatch += check_output(&max_err, &nan_or_inf);

    /* Untimed additional check: the default V is constant, so it cannot
       distinguish incorrect attention weights with the correct row sum.
       Vary V across tokens and dimensions without changing Q/K or the shape. */
    for (int i = 0; i < ELEMENTS; ++i) {
        value[i] = (float)((i * 13 + 1) % 17 - 8) * 0.1f;
    }
    reset_output();
    rc = flash_attn_fp32(query, key, value, output, BATCH, HEADS, SEQ, DH, scale, 0);
    mismatch += rc != 0;
    mismatch += check_output(&max_err, &nan_or_inf);

    return gemmini_emit_report("ah25_flash_attn", "rocket_scalar",
                               "B1/H2/S16/Dh16 FP32 FlashAttention (noncausal)",
                               "MAC", WORK_MAC, t1 - t0, i1 - i0, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err),
                               "same-source FP32 online Softmax; original fixture timed, additional nonconstant V and independent full-matrix reference untimed");
}
