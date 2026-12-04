/* DeepSeek-V2/V3 MLA Batch Decode（在线权重吸收）标准 FP32 C 参考。
 * 单步多请求并发 Decode：每个请求追加 1 个新 token 至压缩 KV 缓存（c_kv + 共享 k_r），
 * 通过矩阵结合律将 Wuk 吸收至 Q 侧、将 Wuv 延迟至压缩空间加权求和之后，避免展开历史 K/V。
 * 接口风格与 app/aihot_fp32/ah28_mla_prefill 对齐。编译参考库时可定义 AIHOT_NO_MAIN 或 CASE_NO_MAIN。
 */
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>

/* MLA Batch Decode 参数规格（行主序、FP32、无偏置、推理模式）。
 * B：并发请求数（默认 4，适配 TPU 4 行硬件瓦片）。
 * KV_max：每条请求 KV 缓存槽容量；kv_len：已有历史槽数（0 <= kv_len < KV_max）。
 * 本次新 token 写入槽 kv_len，参与注意力的有效槽为 0..kv_len（共 kv_len + 1 个槽）；
 * 槽 0..kv_len-1 与 kv_len+1..KV_max-1 保持只读不被改写。
 * D/Dcq/Dckv/H/Dh/Dr/Dv：模型宽度、Q/KV 压缩宽度、头数、每头内容/位置/V 维度。
 */
typedef struct
{
    int B, KV_max, kv_len;
    int D, Dcq, Dckv, H, Dh, Dr, Dv;
    float norm_eps, softmax_scale;
} mla_decode_shape;

typedef struct
{
    const float *Wdkv;     /* [D, Dckv] */
    const float *Wuk;      /* [Dckv, H*Dh] */
    const float *Wuv;      /* [Dckv, H*Dv] */
    const float *Wdq;      /* [D, Dcq] */
    const float *Wuq;      /* [Dcq, H*Dh] */
    const float *Wqr;      /* [Dcq, H*Dr] */
    const float *Wkr;      /* [D, Dr]；各头共享 */
    const float *Wo;       /* [H*Dv, D] */
    const float *q_gamma;  /* [Dcq] */
    const float *kv_gamma; /* [Dckv] */
} mla_decode_weights;

typedef struct
{
    float *ckv_cache; /* [B, KV_max, Dckv]；已过 RMSNorm 的压缩 KV 缓存 */
    float *kr_cache;  /* [B, KV_max, Dr]；已过 RoPE 的共享位置键缓存 */
} mla_decode_kv_cache;

typedef struct
{
    float *cq;     /* [B, Dcq] */
    float *qc;     /* [B, H, Dh] */
    float *q_abs;  /* [B, H, Dckv]；吸收 Wuk^T 后的内容查询 */
    float *qr;     /* [B, H, Dr]；旋转后保留相邻实虚对布局 */
    float *o_lat;  /* [B, H, Dckv]；压缩空间注意力输出 */
    float *heads;  /* [B, H, Dv]；经 Wuv 展开后的各头输出 */
    float *scores; /* [KV_max]；逐请求逐头复用 */
} mla_decode_workspace;

static void gemv_row(int K, int N, const float *x, const float *W, int ldw, float *y)
{
    int j, k;
    for (j = 0; j < N; ++j)
    {
        float sum = 0.f;
        for (k = 0; k < K; ++k)
        {
            sum += x[k] * W[(size_t)k * ldw + j];
        }
        y[j] = sum;
    }
}

static void rmsnorm_vec(float *x, const float *gamma, int cols, float eps)
{
    int c;
    float sum = 0.f;
    for (c = 0; c < cols; ++c)
    {
        sum += x[c] * x[c];
    }
    const float inv = 1.f / sqrtf(sum / (float)cols + eps);
    for (c = 0; c < cols; ++c)
    {
        x[c] = x[c] * inv * gamma[c];
    }
}

static void rope_vec(float *x, const float *cosv, const float *sinv, int dr)
{
    const int pairs = dr / 2;
    int p;
    for (p = 0; p < pairs; ++p)
    {
        const float a = x[2 * p];
        const float b = x[2 * p + 1];
        const float c = cosv[p];
        const float s = sinv[p];
        x[2 * p] = a * c - b * s;
        x[2 * p + 1] = b * c + a * s;
    }
}

/* X/Y：[B, D]。cosv/sinv：[B, Dr/2]，对应各请求当前新 token 位置的旋转表。
 * 所有输入、权重、缓存、工作区及输出互不重叠，缓冲区容量由调用方保证。
 * 不分配内存。成功返回 0；空指针或非法标量/形状返回 -1，不写输出与缓存。
 */
int mla_decode_fp32(const float *X, const mla_decode_weights *w,
                    const mla_decode_shape *p, const float *cosv,
                    const float *sinv, mla_decode_kv_cache *cache,
                    mla_decode_workspace *workspace, float *Y)
{
    if (!X || !w || !p || !cosv || !sinv || !cache || !workspace || !Y)
        return -1;
    if (p->B <= 0 || p->KV_max <= 0 || p->kv_len < 0 || p->kv_len >= p->KV_max ||
        p->D <= 0 || p->Dcq <= 0 || p->Dckv <= 0 || p->H <= 0 || p->Dh <= 0 ||
        p->Dr <= 0 || (p->Dr & 1) || p->Dv <= 0 || p->Dh > INT_MAX - p->Dr ||
        p->H > INT_MAX / (p->Dh + p->Dr) || p->H > INT_MAX / p->Dv ||
        !isfinite(p->norm_eps) || p->norm_eps <= 0.f ||
        !isfinite(p->softmax_scale) || p->softmax_scale <= 0.f)
        return -1;
    if (!w->Wdkv || !w->Wuk || !w->Wuv || !w->Wdq || !w->Wuq || !w->Wqr ||
        !w->Wkr || !w->Wo || !w->q_gamma || !w->kv_gamma ||
        !cache->ckv_cache || !cache->kr_cache ||
        !workspace->cq || !workspace->qc || !workspace->q_abs ||
        !workspace->qr || !workspace->o_lat || !workspace->heads ||
        !workspace->scores)
        return -1;

    const int qk_width = p->H * p->Dh;
    const int rope_width = p->H * p->Dr;
    const int v_width = p->H * p->Dv;
    const int pairs = p->Dr / 2;
    const int valid_kv = p->kv_len + 1;

    for (int bi = 0; bi < p->B; ++bi)
    {
        const float *xb = X + (size_t)bi * p->D;
        const float *cb = cosv + (size_t)bi * pairs;
        const float *sb = sinv + (size_t)bi * pairs;
        float *ckv_base = cache->ckv_cache + (size_t)bi * p->KV_max * p->Dckv;
        float *kr_base = cache->kr_cache + (size_t)bi * p->KV_max * p->Dr;
        float *ckv_new = ckv_base + (size_t)p->kv_len * p->Dckv;
        float *kr_new = kr_base + (size_t)p->kv_len * p->Dr;

        float *cqb = workspace->cq + (size_t)bi * p->Dcq;
        float *qcb = workspace->qc + (size_t)bi * qk_width;
        float *qabs_b = workspace->q_abs + (size_t)bi * p->H * p->Dckv;
        float *qrb = workspace->qr + (size_t)bi * rope_width;
        float *olat_b = workspace->o_lat + (size_t)bi * p->H * p->Dckv;
        float *head_b = workspace->heads + (size_t)bi * v_width;
        float *scores = workspace->scores;

        /* 第 1 段：当前 token 的压缩 KV 投影 + RMSNorm，追加至槽 kv_len。 */
        gemv_row(p->D, p->Dckv, xb, w->Wdkv, p->Dckv, ckv_new);
        rmsnorm_vec(ckv_new, w->kv_gamma, p->Dckv, p->norm_eps);

        /* 第 2 段：共享位置键 Kr 投影 + RoPE，追加至槽 kv_len。 */
        gemv_row(p->D, p->Dr, xb, w->Wkr, p->Dr, kr_new);
        rope_vec(kr_new, cb, sb, p->Dr);

        /* 第 3 段：Q 下投影 + RMSNorm + Qc/Qr 上投影 + Qr RoPE。 */
        gemv_row(p->D, p->Dcq, xb, w->Wdq, p->Dcq, cqb);
        rmsnorm_vec(cqb, w->q_gamma, p->Dcq, p->norm_eps);
        gemv_row(p->Dcq, qk_width, cqb, w->Wuq, qk_width, qcb);
        gemv_row(p->Dcq, rope_width, cqb, w->Wqr, rope_width, qrb);

        /* 第 4 段：逐头权重吸收 + 压缩空间注意力 + Wuv 展开。 */
        for (int hi = 0; hi < p->H; ++hi)
        {
            const float *qc_h = qcb + (size_t)hi * p->Dh;
            float *qr_h = qrb + (size_t)hi * p->Dr;
            float *qabs_h = qabs_b + (size_t)hi * p->Dckv;
            float *olat_h = olat_b + (size_t)hi * p->Dckv;
            float *head_h = head_b + (size_t)hi * p->Dv;

            rope_vec(qr_h, cb, sb, p->Dr);

            /* 4.1 在线吸收 Wuk：q_abs[h, c] = sum_d qc[h, d] * Wuk[c, h*Dh + d] */
            for (int c = 0; c < p->Dckv; ++c)
            {
                const float *wuk_row = w->Wuk + (size_t)c * qk_width + (size_t)hi * p->Dh;
                float acc = 0.f;
                for (int d = 0; d < p->Dh; ++d)
                {
                    acc += qc_h[d] * wuk_row[d];
                }
                qabs_h[c] = acc;
            }

            /* 4.2 压缩空间打分：直接对 ckv_cache[0..kv_len] 与 kr_cache[0..kv_len] 点积 */
            float tmax = -FLT_MAX;
            for (int n = 0; n < valid_kv; ++n)
            {
                const float *ckv_n = ckv_base + (size_t)n * p->Dckv;
                const float *kr_n = kr_base + (size_t)n * p->Dr;
                float content_dot = 0.f, rope_dot = 0.f;
                for (int c = 0; c < p->Dckv; ++c)
                {
                    content_dot += qabs_h[c] * ckv_n[c];
                }
                for (int d = 0; d < p->Dr; ++d)
                {
                    rope_dot += qr_h[d] * kr_n[d];
                }
                scores[n] = (content_dot + rope_dot) * p->softmax_scale;
                tmax = fmaxf(tmax, scores[n]);
            }

            /* 4.3 安全 Softmax */
            float tsum = 0.f;
            for (int n = 0; n < valid_kv; ++n)
            {
                scores[n] = expf(scores[n] - tmax);
                tsum += scores[n];
            }
            for (int n = 0; n < valid_kv; ++n)
            {
                scores[n] /= tsum;
            }

            /* 4.4 压缩空间加权和：o_lat[h, c] = sum_n P[n] * ckv_cache[n, c] */
            for (int c = 0; c < p->Dckv; ++c)
            {
                float acc = 0.f;
                for (int n = 0; n < valid_kv; ++n)
                {
                    acc += scores[n] * ckv_base[(size_t)n * p->Dckv + c];
                }
                olat_h[c] = acc;
            }

            /* 4.5 展开至每头 V 维度：heads[h, dv] = sum_c o_lat[h, c] * Wuv[c, h*Dv + dv] */
            for (int dv = 0; dv < p->Dv; ++dv)
            {
                float acc = 0.f;
                for (int c = 0; c < p->Dckv; ++c)
                {
                    acc += olat_h[c] * w->Wuv[(size_t)c * v_width + (size_t)hi * p->Dv + dv];
                }
                head_h[dv] = acc;
            }
        }

        /* 第 5 段：汇头输出投影 Wo -> Y[bi, 0..D-1] */
        gemv_row(v_width, p->D, head_b, w->Wo, p->D, Y + (size_t)bi * p->D);
    }

    return 0;
}

#if !defined(AIHOT_NO_MAIN) && !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
/* 自测辅助：显式展开历史 K/V 的朴素路径，用于验证权重吸收数学等价性。 */
static void naive_expanded_mla_decode(
    const float *X, const mla_decode_weights *w, const mla_decode_shape *p,
    const float *cosv, const float *sinv, const float *ckv_cache,
    const float *kr_cache, float *Y_ref)
{
    const int qk_w = p->H * p->Dh;
    const int rope_w = p->H * p->Dr;
    const int v_w = p->H * p->Dv;
    const int pairs = p->Dr / 2;
    const int valid_kv = p->kv_len + 1;

    float cq[64], qc[128], qr[64], kc[32 * 128], v[32 * 128], scores[32], heads[128];
    for (int bi = 0; bi < p->B; ++bi)
    {
        const float *xb = X + (size_t)bi * p->D;
        const float *cb = cosv + (size_t)bi * pairs;
        const float *sb = sinv + (size_t)bi * pairs;
        const float *ckv_base = ckv_cache + (size_t)bi * p->KV_max * p->Dckv;
        const float *kr_base = kr_cache + (size_t)bi * p->KV_max * p->Dr;

        gemv_row(p->D, p->Dcq, xb, w->Wdq, p->Dcq, cq);
        rmsnorm_vec(cq, w->q_gamma, p->Dcq, p->norm_eps);
        gemv_row(p->Dcq, qk_w, cq, w->Wuq, qk_w, qc);
        gemv_row(p->Dcq, rope_w, cq, w->Wqr, rope_w, qr);

        for (int n = 0; n < valid_kv; ++n)
        {
            gemv_row(p->Dckv, qk_w, ckv_base + (size_t)n * p->Dckv, w->Wuk, qk_w, kc + (size_t)n * qk_w);
            gemv_row(p->Dckv, v_w, ckv_base + (size_t)n * p->Dckv, w->Wuv, v_w, v + (size_t)n * v_w);
        }

        for (int hi = 0; hi < p->H; ++hi)
        {
            float *qr_h = qr + (size_t)hi * p->Dr;
            rope_vec(qr_h, cb, sb, p->Dr);

            float tmax = -FLT_MAX;
            for (int n = 0; n < valid_kv; ++n)
            {
                float cdot = 0.f, rdot = 0.f;
                for (int d = 0; d < p->Dh; ++d)
                    cdot += qc[hi * p->Dh + d] * kc[n * qk_w + hi * p->Dh + d];
                for (int d = 0; d < p->Dr; ++d)
                    rdot += qr_h[d] * kr_base[n * p->Dr + d];
                scores[n] = (cdot + rdot) * p->softmax_scale;
                tmax = fmaxf(tmax, scores[n]);
            }
            float tsum = 0.f;
            for (int n = 0; n < valid_kv; ++n)
            {
                scores[n] = expf(scores[n] - tmax);
                tsum += scores[n];
            }
            for (int n = 0; n < valid_kv; ++n)
                scores[n] /= tsum;

            for (int dv = 0; dv < p->Dv; ++dv)
            {
                float acc = 0.f;
                for (int n = 0; n < valid_kv; ++n)
                    acc += scores[n] * v[n * v_w + hi * p->Dv + dv];
                heads[hi * p->Dv + dv] = acc;
            }
        }
        gemv_row(v_w, p->D, heads, w->Wo, p->D, Y_ref + (size_t)bi * p->D);
    }
}

int main(void)
{
    enum
    {
        batch = 4,
        kv_max = 32,
        kv_len = 31,
        dim = 64,
        q_rank = 24,
        kv_rank = 16,
        heads = 4,
        head_dim = 16,
        rope_dim = 8,
        value_dim = 12
    };
    mla_decode_shape shape = {
        batch, kv_max, kv_len, dim, q_rank, kv_rank, heads, head_dim, rope_dim,
        value_dim, 1e-6f, 1.f / sqrtf((float)(head_dim + rope_dim))};

    float x[batch * dim];
    float wdkv[dim * kv_rank], wdq[dim * q_rank];
    float wuk[kv_rank * heads * head_dim], wuv[kv_rank * heads * value_dim];
    float wuq[q_rank * heads * head_dim], wqr[q_rank * heads * rope_dim];
    float wkr[dim * rope_dim], wo[heads * value_dim * dim];
    float q_gamma[q_rank], kv_gamma[kv_rank];
    float ckv_cache[batch * kv_max * kv_rank];
    float kr_cache[batch * kv_max * rope_dim];
    float cosv[batch * (rope_dim / 2)], sinv[batch * (rope_dim / 2)];

    float cq[batch * q_rank], qc[batch * heads * head_dim];
    float q_abs[batch * heads * kv_rank], qr[batch * heads * rope_dim];
    float o_lat[batch * heads * kv_rank], head_out[batch * heads * value_dim];
    float scores[kv_max], y[batch * dim], y_naive[batch * dim];

    for (int i = 0; i < batch * dim; ++i)
        x[i] = (float)(i % 17 - 8) * 0.0625f;
    for (int i = 0; i < dim * kv_rank; ++i)
        wdkv[i] = (float)(i % 7 - 3) * 0.03125f;
    for (int i = 0; i < dim * q_rank; ++i)
        wdq[i] = (float)(i % 11 - 5) * 0.03125f;
    for (int i = 0; i < kv_rank * heads * head_dim; ++i)
        wuk[i] = (float)(i % 5 - 2) * 0.03125f;
    for (int i = 0; i < kv_rank * heads * value_dim; ++i)
        wuv[i] = (float)(i % 7 - 3) * 0.03125f;
    for (int i = 0; i < q_rank * heads * head_dim; ++i)
        wuq[i] = (float)(i % 11 - 5) * 0.03125f;
    for (int i = 0; i < q_rank * heads * rope_dim; ++i)
        wqr[i] = (float)(i % 13 - 6) * 0.03125f;
    for (int i = 0; i < dim * rope_dim; ++i)
        wkr[i] = (float)(i % 9 - 4) * 0.03125f;
    for (int i = 0; i < heads * value_dim * dim; ++i)
        wo[i] = (float)(i % 7 - 3) * 0.03125f;
    for (int i = 0; i < q_rank; ++i)
        q_gamma[i] = 1.f + (float)(i % 3) * 0.125f;
    for (int i = 0; i < kv_rank; ++i)
        kv_gamma[i] = 1.f + (float)(i % 5) * 0.0625f;
    for (int i = 0; i < batch * kv_max * kv_rank; ++i)
        ckv_cache[i] = (float)((i * 3 + 1) % 13 - 6) * 0.0625f;
    for (int i = 0; i < batch * kv_max * rope_dim; ++i)
        kr_cache[i] = (float)((i * 5 + 2) % 11 - 5) * 0.0625f;
    for (int bi = 0; bi < batch; ++bi)
    {
        for (int p = 0; p < rope_dim / 2; ++p)
        {
            const float angle = (float)(kv_len + bi) * powf(10000.f, -(float)(2 * p) / rope_dim);
            cosv[bi * (rope_dim / 2) + p] = cosf(angle);
            sinv[bi * (rope_dim / 2) + p] = sinf(angle);
        }
    }

    mla_decode_weights weights = {wdkv, wuk, wuv, wdq, wuq, wqr, wkr, wo, q_gamma, kv_gamma};
    mla_decode_kv_cache cache = {ckv_cache, kr_cache};
    mla_decode_workspace ws = {cq, qc, q_abs, qr, o_lat, head_out, scores};

    if (mla_decode_fp32(x, &weights, &shape, cosv, sinv, &cache, &ws, y) != 0)
    {
        printf("FAIL: mla_decode_fp32 returned error\n");
        return 1;
    }

    naive_expanded_mla_decode(x, &weights, &shape, cosv, sinv, ckv_cache, kr_cache, y_naive);
    float max_err = 0.f;
    for (int i = 0; i < batch * dim; ++i)
    {
        float diff = fabsf(y[i] - y_naive[i]);
        if (diff > max_err)
            max_err = diff;
    }
    printf("PASS: mla_decode_fp32 B=%d KV=%d/%d D=%d H=%d Dh=%d Dr=%d Dv=%d y[0]=%.9g max_absorb_err=%.3e\n",
           batch, kv_len + 1, kv_max, dim, heads, head_dim, rope_dim, value_dim, y[0], max_err);
    return (max_err < 1e-5f) ? 0 : 2;
}
#endif
