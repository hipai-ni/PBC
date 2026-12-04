/*
 * Description:
 *   Complete logical bit-match C reference for the first MHA Decode comparison
 *   path. The canonical specialization is D_MODEL=32, NUM_HEADS=2,
 *   HEAD_DIM=16, KV_MAX=32, historical kv_len=7 and total_kv=8. The case
 *   parameters are assigned at the beginning of each stage entry; loop bounds,
 *   strides and active cardinalities use those variables.
 *
 *   The complete logical path is split into three independent stage entries:
 *     U: Q/K/V projection with direct K/V cache commit, Q*K^T, scale/max,
 *        signed EXP placeholder and sum;
 *     T: signed integer normalize and P*V;
 *     O: output projection by Wo.
 *
 *   K/V projection values are written directly to the current KV Cache token.
 *   There is no persistent k_new/v_new buffer or separate cache-copy stage.
 *
 *   The restricted source intentionally has no preprocessor directives,
 *   external calls, multidimensional arrays or local arrays. uint32_t and
 *   int32_t are supplied by the compiler's restricted-C prelude, matching the
 *   current Attention Lite UPU source convention.
 *
 *   Temporary numeric substitutions:
 *     - quantized inputs, weights and K/V cache use unsigned 32-bit words;
 *     - projection and Q*K dot products use unsigned 32-bit accumulation;
 *     - approved D32 integer scale is right shift 2, division by sqrt(16);
 *     - exp(score - max) is represented by signed delta followed by shift 0;
 *     - score_work, max_score and sum use signed 32-bit words;
 *     - normalize uses ordinary signed integer division toward zero;
 *     - P*V and Wo use signed 32-bit accumulation.
 *
 * Revision:
 *   r0p12 / 2026-09-11 / ym+gpt-6-astra: Promote D32/H2/M1 with shift2 and MB13 row-major V cache; retain explicit legacy specializations in the checker tools.
 *   r0p11 / 2026-09-10 / ym+gpt-6-astra: Add explicit V layout parameter; value 1 is compact token-banked physical cache for the approved main program.
 *   r0p10 / 2026-09-10 / ym+gpt-6-astra: Use approved N8 debug token count; preserve cache capacity and strides.
 *   r0p9 - 2026-09-09 - ym+gpt-6-astra
 *           Synchronize D16/shift1 with the approved bounded profile: x/weights
 *           0..15, initial cache 0..255; signed operations remain checked by host preflight.
 *   r0p8 - 2026-09-09 - ym+gpt-6-astra
 *           Point to consolidated MHA.md and tools/numeric_preflight.py.
 *   r0p7 - 2026-09-09 - ym+gpt-6-astra
 *           Document approved no-signed-overflow input preconditions and host
 *           preflight entry; preserve arithmetic, unsigned wrap and stage ABI.
 *   r0p6 - 2026-09-05 - ym+gpt6-astra-medium
 *           Match approved Q then K then V projection commit order; retain
 *           direct cache writes and all later-stage numeric semantics.
 *   r0p5 - 2026-09-02 - ym+gpt5.6-luna-max
 *           Fuse K/V projection with direct writes to the current K/V cache
 *           token. Remove persistent k_new/v_new buffers and the separate
 *           cache-copy loop while retaining the destination write checkpoint.
 *   r0p4 - 2026-09-02 - ym+gpt5.6-luna-max
 *           Implement the complete logical T/O bit-match stages: signed
 *           normalize, P*V and Wo projection. Replace the reserved declarations
 *           with independent stage entries that can be checked in U->T->O order.
 *   r0p3 - 2026-09-02 - ym+gpt5.6-luna-max
 *           Move shape, active-length and stride settings into variables
 *           assigned at the beginning of the U-stage function. Keep maximum
 *           one-bank buffer capacities for compile-time specializations and
 *           derive all active loop bounds and addresses from those variables.
 *   r0p2 - 2026-09-02 - ym+gpt5.6-luna-max
 *           Shrink the canonical shape to D_MODEL=32, NUM_HEADS=2,
 *           HEAD_DIM=16, KV_MAX=32 and total_kv=16 so each square weight
 *           matrix and each full K/V cache fit in one 1024-word UDM bank.
 *           Update the canonical scale from shift 3 to exact shift 2.
 *   r0p1 - 2026-09-02 - ym+gpt5.6-luna-max
 *           Preserve the floating-point reference in _original.c and add a
 *           fixed-shape, flattened, integer UPU comparison source through the
 *           sum_done boundary. Use scale shift 3 and EXP placeholder shift 0.
 *
 * ToDo:
 *   - Freeze quantization scales and out-of-range unsigned-to-signed conversion
 *     behavior. Signed overflow is forbidden by the approved input contract.
 *   - Add compile-time specialization generation for the entry assignments,
 *     including NUM_HEADS, HEAD_DIM, total_kv and scale_shift.
 *   - Add the U/T/O stage configuration, fixture, checker and physical packing
 *     adapter for the first UPU/TPU image.
 *   - Verify direct MWA/MWD address-data pairing and cache-write drain in UPU.
 */

#include <stdint.h>
#include "coral_host.h"

/* ============ 0. Temporary EXP boundary ============ */

/*
 * Approved input preconditions (MHA.md): each signed
 * subtraction, product, accumulation prefix and quotient must fit int32_t.
 * Every divisor must be nonzero; INT32_MIN / -1 is forbidden. A host must
 * validate BEFORE calling these unchecked restricted-C entries, for example
 * with tools/numeric_preflight.py. Invalid inputs have no expected output.
 * No saturation, signed wrap, widened device accumulator or silent early return
 * is introduced. Projection and QK retain their existing uint32_t modulo MAC.
 * V/Wo conversions above INT32_MAX remain a separate unresolved contract;
 * the host preflight reports them without assuming negative weight semantics.
 */

int32_t exp_placeholder_shift0(int32_t delta)
{
    int32_t result;

    /*
     * Frozen temporary replacement for expf(delta): the signed delta passes
     * through one logical shifter operation with shift amount 0.
     */
    result = delta >> 0;

    return result;
}

/* ============ 1. First specialization and buffer capacities ============ */

/*
 * The canonical entry assignments are:
 *   d_model=32, num_heads=2, head_dim=16,
 *   kv_max=32, kv_len=7, total_kv=8, scale_shift=2.
 *
 * The array declarations use maximum supported capacities:
 *   x, q:              [32]
 *   wq, wk, wv, wo:    active row-major [32 * 32], capacity [1024]
 *   cache:             active [head * 512 + token * 16 + lane], [1024] per cache
 *   score arrays:      [128] for up to 4 heads * 32 active tokens
 *   head sidecars:     [4] for up to 4 heads
 *
 * Entry assignments must preserve:
 *   d_model = num_heads * head_dim
 *   total_kv = kv_len + 1
 *   total_kv <= kv_max
 *   num_heads <= 4 and total_kv <= 32
 *
 * Other shapes are compile-time specializations only. Their head dimension,
 * scale shift, active cardinalities and expected data must be regenerated
 * together; this source records the canonical NUM_HEADS=2 path.
 */

/* ============ 2. U-stage MHA preprocessing ============ */

void mha_decode_u_preprocess(
    const uint32_t x[32],
    const uint32_t wq[1024],
    const uint32_t wk[1024],
    const uint32_t wv[1024],
    uint32_t k_cache[1024],
    uint32_t v_cache[1024],
    uint32_t q[32],
    int32_t scaled_score[128],
    int32_t max_score[4],
    int32_t score_work[128],
    int32_t sum[4])
{
    int32_t d_model;
    int32_t num_heads;
    int32_t head_dim;
    int32_t kv_max;
    int32_t kv_len;
    int32_t total_kv;
    int32_t scale_shift;
    int32_t weight_stride;
    int32_t cache_token_stride;
    int32_t cache_head_stride;
    int32_t cache_token_base;
    int32_t v_cache_layout;
    int32_t v_index;
    int32_t score_stride;
    int32_t i;
    int32_t j;
    int32_t h;
    int32_t d;
    int32_t n;

    /* ============ 2.0. Entry parameters and derived strides ============ */

    /*
     * These are case parameters, not runtime ABI inputs in this revision.
     * Change the assignments, regenerate the specialization and rerun the
     * corresponding reference/checker before using a different shape.
     */
    d_model = 32;
    num_heads = 2;
    head_dim = d_model / num_heads;
    kv_max = 32;
    kv_len = 7;
    total_kv = kv_len + 1;
    scale_shift = 2;

    weight_stride = d_model;
    cache_token_stride = head_dim;
    cache_head_stride = kv_max * cache_token_stride;
    cache_token_base = kv_len * cache_token_stride;
    v_cache_layout = 0;
    score_stride = total_kv;

    /* ============ 2.1. Q / K / V projection with direct cache commit ============ */

    /*
     * Complete Q, then K, then V, each in logical j order. The stage-1 TPU
     * plan tiles that order in windows of eight outputs; this scalar oracle
     * expresses the same final commit order without physical partial buffers.
     *
     * The cache write is the K/V projection commit. It replaces a persistent
     * k_new/v_new buffer followed by a second copy stage.
     */
    for (h = 0; h < num_heads; ++h) {
        for (d = 0; d < head_dim; ++d) {
            uint32_t q_acc;
            j = h * head_dim + d;
            q_acc = 0;
            for (i = 0; i < d_model; ++i)
                q_acc += x[i] * wq[i * weight_stride + j];
            q[j] = q_acc;
        }
    }
    for (h = 0; h < num_heads; ++h) {
        for (d = 0; d < head_dim; ++d) {
            uint32_t k_acc;
            j = h * head_dim + d;
            k_acc = 0;
            for (i = 0; i < d_model; ++i)
                k_acc += x[i] * wk[i * weight_stride + j];
            k_cache[h * cache_head_stride + cache_token_base + d] = k_acc;
        }
    }
    for (h = 0; h < num_heads; ++h) {
        for (d = 0; d < head_dim; ++d) {
            uint32_t v_acc;
            j = h * head_dim + d;
            v_acc = 0;
            for (i = 0; i < d_model; ++i)
                v_acc += x[i] * wv[i * weight_stride + j];
            v_index = h * cache_head_stride + cache_token_base + d;
            if (v_cache_layout == 1)
                v_index = (kv_len % 4) * (num_heads * (head_dim / 4) * kv_max)
                        + h * (head_dim / 4) * kv_max + (d / 4) * kv_max
                        + 4 * (kv_len / 4) + d % 4;
            v_cache[v_index] = v_acc;
        }
    }

    /* ============ 2.2. Per-head Q * K^T and scale/max ============ */

    /*
     * The approved HEAD_DIM=8 integer specialization uses scale_shift=1.
     * It is a deliberate integer scale, not exact division by sqrt(8).
     * Signed representability and sum!=0 are preflight requirements; changing
     * shape or scale requires a new matching numeric contract.
     */
    for (h = 0; h < num_heads; ++h) {
        for (n = 0; n < total_kv; ++n) {
            uint32_t acc;

            acc = 0;
            for (d = 0; d < head_dim; ++d)
                acc += q[h * head_dim + d]
                     * k_cache[h * cache_head_stride
                               + n * cache_token_stride + d];
            scaled_score[h * score_stride + n] =
                (int32_t)(acc >> scale_shift);
        }

        max_score[h] = scaled_score[h * score_stride];
        for (n = 0; n < total_kv; ++n) {
            if (scaled_score[h * score_stride + n] > max_score[h])
                max_score[h] = scaled_score[h * score_stride + n];
        }
    }

    /* ============ 2.3. Signed EXP placeholder and sum ============ */

    /*
     * This is the U/B boundary used by the current Attention Lite plan:
     * score_work and sum are committed, then T may consume them. Normalized
     * score is deliberately not produced in this U-stage function.
     */
    for (h = 0; h < num_heads; ++h) {
        sum[h] = 0;
        for (n = 0; n < total_kv; ++n) {
            int32_t delta;

            delta = scaled_score[h * score_stride + n] - max_score[h];
            score_work[h * score_stride + n] =
                exp_placeholder_shift0(delta);
            sum[h] += score_work[h * score_stride + n];
        }
    }
}

/* ============ 3. T-stage normalize and P*V ============ */

/*
 * This stage is the logical value reference for the TensorCore boundary.
 * It does not model TPU load/compute, ping/pang, FIFO or cycle timing.
 *
 * normalized_score is exposed for intermediate bit-match checking. In the
 * integrated design it is a stream into the TensorCore input path, not a new
 * persistent U-stage buffer.
 */
void mha_decode_t_normalize_tensorcore(
    const int32_t score_work[128],
    const int32_t sum[4],
    const uint32_t v_cache[1024],
    int32_t normalized_score[128],
    int32_t attn_out[32])
{
    int32_t d_model;
    int32_t num_heads;
    int32_t head_dim;
    int32_t kv_max;
    int32_t kv_len;
    int32_t total_kv;
    int32_t cache_token_stride;
    int32_t cache_head_stride;
    int32_t v_cache_layout;
    int32_t v_index;
    int32_t score_stride;
    int32_t h;
    int32_t d;
    int32_t n;

    /* ============ 3.0. Entry parameters and derived strides ============ */

    d_model = 32;
    num_heads = 2;
    head_dim = d_model / num_heads;
    kv_max = 32;
    kv_len = 7;
    total_kv = kv_len + 1;

    cache_token_stride = head_dim;
    cache_head_stride = kv_max * cache_token_stride;
    score_stride = total_kv;

    /* ============ 3.1. Signed integer normalize ============ */
    v_cache_layout = 0;

    /*
     * The U-stage sum is required to be non-zero by the fixture contract.
     * Division follows the restricted C signed integer rule and truncates
     * toward zero.
     */
    for (h = 0; h < num_heads; ++h) {
        for (n = 0; n < total_kv; ++n)
            normalized_score[h * score_stride + n] =
                score_work[h * score_stride + n] / sum[h];
    }

    /* ============ 3.2. Per-head P * V ============ */

    for (h = 0; h < num_heads; ++h) {
        for (d = 0; d < head_dim; ++d) {
            int32_t acc;

            acc = 0;
            for (n = 0; n < total_kv; ++n) {
                v_index = h * cache_head_stride + n * cache_token_stride + d;
                if (v_cache_layout == 1)
                    v_index = (n % 4) * (num_heads * (head_dim / 4) * kv_max)
                            + h * (head_dim / 4) * kv_max + (d / 4) * kv_max
                            + 4 * (n / 4) + d % 4;
                acc += normalized_score[h * score_stride + n]
                     * (int32_t)v_cache[v_index];
            }
            attn_out[h * head_dim + d] = acc;
        }
    }
}

/* ============ 4. O-stage output projection ============ */

/*
 * This stage is the logical value reference for:
 *   active attn_out[16] * Wo[16][16] -> y[16], within maximum capacities below
 *
 * It uses the same row-major weight layout and signed accumulator semantics as
 * the projection portion of the MHA reference; it does not model TPU tiling.
 */
void mha_decode_o_projection(
    const int32_t attn_out[32],
    const uint32_t wo[1024],
    int32_t y[32])
{
    int32_t d_model;
    int32_t weight_stride;
    int32_t i;
    int32_t j;

    /* ============ 4.0. Entry parameters and derived strides ============ */

    d_model = 32;
    weight_stride = d_model;

    /* ============ 4.1. Row-major Wo projection ============ */

    for (j = 0; j < d_model; ++j) {
        int32_t acc;

        acc = 0;
        for (i = 0; i < d_model; ++i)
            acc += attn_out[i]
                 * (int32_t)wo[i * weight_stride + j];
        y[j] = acc;
    }
}

/*
 * Complete logical comparison order:
 *
 *   mha_decode_u_preprocess(...)
 *       -> mha_decode_t_normalize_tensorcore(...)
 *       -> mha_decode_o_projection(...)
 *
 * The entries are intentionally independent because the current restricted-C
 * frontend does not support void function calls. A host checker or future
 * deployment runner chains their caller-owned buffers in this order.
 */

/*
 * Host entry for the Coral runner. Buffers are static so they sit in DTCM
 * instead of the stack. Fixture: identity Wq/Wk/Wo, Wv = 0, x = 1,
 * K tokens 1..6 = 1, V token 0 = 1. U writes K/V token 7.
 * Scores are 0,4,4,4,4,4,4,4; sum = -4; token 0 normalizes to 1.
 * P*V then Wo identity yields y[0..31] = 1.
 */
static uint32_t mha_x[32];
static uint32_t mha_wq[1024];
static uint32_t mha_wk[1024];
static uint32_t mha_wv[1024];
static uint32_t mha_wo[1024];
static uint32_t mha_k_cache[1024];
static uint32_t mha_v_cache[1024];
static uint32_t mha_q[32];
static int32_t mha_scaled_score[128];
static int32_t mha_max_score[4];
static int32_t mha_score_work[128];
static int32_t mha_sum[4];
static int32_t mha_normalized[128];
static int32_t mha_attn_out[32];
static int32_t mha_y[32];

int main(void)
{
    int32_t i;
    int32_t h;
    int32_t n;
    int32_t d;
    int32_t errors;
    int32_t batch;
    uint64_t t0;
    uint64_t t3;
    uint64_t us;
    uint64_t ts;
    uint64_t os;

    for (i = 0; i < 32; ++i)
        mha_x[i] = 1;
    for (i = 0; i < 1024; ++i) {
        mha_wq[i] = 0;
        mha_wk[i] = 0;
        mha_wv[i] = 0;
        mha_wo[i] = 0;
        mha_k_cache[i] = 0;
        mha_v_cache[i] = 0;
    }
    for (i = 0; i < 32; ++i) {
        mha_wq[i * 32 + i] = 1;
        mha_wk[i * 32 + i] = 1;
        mha_wo[i * 32 + i] = 1;
    }
    for (h = 0; h < 2; ++h) {
        for (n = 1; n < 7; ++n)
            for (d = 0; d < 16; ++d)
                mha_k_cache[h * 512 + n * 16 + d] = 1;
        for (d = 0; d < 16; ++d)
            mha_v_cache[h * 512 + d] = 1;
    }

    errors = 0;
    us = 0;
    ts = 0;
    os = 0;
    t0 = rd_cycles();
    for (batch = 0; batch < 4; ++batch) {
        uint64_t a0 = rd_cycles();
        mha_decode_u_preprocess(
            mha_x, mha_wq, mha_wk, mha_wv,
            mha_k_cache, mha_v_cache, mha_q,
            mha_scaled_score, mha_max_score, mha_score_work, mha_sum);
        uint64_t a1 = rd_cycles();
        mha_decode_t_normalize_tensorcore(
            mha_score_work, mha_sum, mha_v_cache,
            mha_normalized, mha_attn_out);
        uint64_t a2 = rd_cycles();
        mha_decode_o_projection(mha_attn_out, mha_wo, mha_y);
        uint64_t a3 = rd_cycles();
        us += a1 - a0;
        ts += a2 - a1;
        os += a3 - a2;
        for (i = 0; i < 32; ++i)
            if (mha_y[i] != 1)
                errors++;
        if (mha_sum[0] != -4)
            errors++;
    }
    t3 = rd_cycles();
    printf("ah27_mha y0=%d y31=%d sum0=%d errors=%d\n",
           mha_y[0], mha_y[31], mha_sum[0], errors);
    printf("cycle u %llu t %llu o %llu total %llu\n",
           (unsigned long long)us,
           (unsigned long long)ts,
           (unsigned long long)os,
           (unsigned long long)(t3 - t0));
    printf(errors ? "ah27_mha: FAIL\n" : "ah27_mha: PASS\n");
    return errors ? 1 : 0;
}
