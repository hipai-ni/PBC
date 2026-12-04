/* DeepSeek-V2 MLA 的完整因果 Prefill C 参考。
 * 保留原 benchmark aihot/cpu/mla.c 的低秩投影、标量 GEMM 和逐行注意力路径。
 * 按论文附录 C 补齐解耦 RoPE、因果注意力和 Wo；低秩 RMSNorm 对齐官方实现。
 * 当前不含 Decode 缓存；位置表及缩放参数由调用方准备，接口与容量说明见下。
 * 修订 2026-11-09：补齐完整 Prefill，分离 Q/KV 压缩维度与 QK/V 展开维度。
 */
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>

/* 完整、无缓存的因果 Prefill；行主序、FP32、无偏置、推理模式。
 * B/S/D：batch、序列长度、模型宽度；Dcq/Dckv：Q/KV 压缩宽度。
 * H：头数；Dh/Dr/Dv：每头内容 QK、位置 QK、V 的宽度。
 * Dr 为正偶数，其余维度为正；norm_eps、softmax_scale 为有限正数。
 * 普通 RoPE 的 softmax_scale=1/sqrt(Dh+Dr)；YaRN 的修正由调用方提供。
 */
typedef struct
{
    int B, S, D, Dcq, Dckv, H, Dh, Dr, Dv;
    float norm_eps, softmax_scale;
} mla_shape;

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
} mla_weights;

typedef struct
{
    float *cq;     /* [B, S, Dcq]；下投影后原地 RMSNorm */
    float *Ckv;    /* [B, S, Dckv]；下投影后原地 RMSNorm */
    float *Qc;     /* [B, S, H, Dh] */
    float *Qr;     /* [B, S, H, Dr]；旋转后保留相邻实虚对布局 */
    float *Kc;     /* [B, S, H, Dh] */
    float *Kr;     /* [B, S, Dr]；旋转后保留相邻实虚对布局 */
    float *V;      /* [B, S, H, Dv] */
    float *heads;  /* [B, S, H, Dv]；Wo 前的各头结果 */
    float *scores; /* [S]；复用为一行分数、指数和概率 */
} mla_workspace;

static void gemm_nn(int M, int N, int K, const float *A, int lda, const float *B, int ldb,
                    float *C, int ldc)
{
    int i, j, k;
    /* i/j 迭代间无依赖（A/B 与 C 不重叠）：各 (i,j) 单独求 sum，写 C[i,j]。 */
    for (i = 0; i < M; ++i)
    {
        for (j = 0; j < N; ++j)
        {
            float sum = 0.f;
            /* 迭代间有依赖：第 k 次的 sum -> 第 k+1 次加法。 */
            for (k = 0; k < K; ++k)
            {
                sum += A[(size_t)i * lda + k] * B[(size_t)k * ldb + j];
            }
            /* 点积循环完成 -> 写 C[i,j]。 */
            C[(size_t)i * ldc + j] = sum;
        }
    }
}
static void rmsnorm_rows(float *x, const float *gamma, int rows, int cols, float eps)
{
    /* 各行独立；平方和归约完成后才原地改写该行。 */
    for (int r = 0; r < rows; ++r)
    {
        float *row = x + (size_t)r * cols;
        float sum = 0.f;
        for (int c = 0; c < cols; ++c)
        {
            sum += row[c] * row[c];
        }
        const float inv = 1.f / sqrtf(sum / (float)cols + eps);
        for (int c = 0; c < cols; ++c)
        {
            row[c] = row[c] * inv * gamma[c];
        }
    }
}

static void rope_rows(float *x, const float *cosv, const float *sinv,
                      int tokens, int heads, int dr)
{
    /* 投影的相邻维构成旋转对。官方先将偶/奇维分到两半再 rotate_half；
     * 这里保留相邻对布局。Q/K 使用同一置换，因此位置点积与官方表示等价。
     */
    const int pairs = dr / 2;
    for (int t = 0; t < tokens; ++t)
    {
        for (int h = 0; h < heads; ++h)
        {
            float *row = x + ((size_t)t * heads + h) * dr;
            for (int p = 0; p < pairs; ++p)
            {
                const float a = row[2 * p], b = row[2 * p + 1];
                const float c = cosv[(size_t)t * pairs + p];
                const float s = sinv[(size_t)t * pairs + p];
                row[2 * p] = a * c - b * s;
                row[2 * p + 1] = b * c + a * s;
            }
        }
    }
}

static void mla_attn_head(const float *Qc, const float *Qr, const float *Kc,
                          const float *Kr, const float *V, float *O, float *scores,
                          const mla_shape *shape, int hi)
{
    const int s = shape->S, dh = shape->Dh, dr = shape->Dr, dv = shape->Dv;
    const int qk_width = shape->H * dh, rope_width = shape->H * dr;
    const int v_width = shape->H * dv;
    /* i 间有工作区复用顺序：上一行 PV 读完 scores -> 下一行 QK 改写 scores。
     * 各参数对象不重叠时，不同行的输出结果互不依赖。
     */
    for (int i = 0; i < s; ++i)
    {
        float tmax = -FLT_MAX, tsum = 0.f;
        /* 只枚举 j<=i，等价于未来分数为 -inf；不读取未来 K/V。 */
        for (int j = 0; j <= i; ++j)
        {
            float content_dot = 0.f, rope_dot = 0.f;
            /* 各点积内部有归约依赖：第 di 次累加 -> 第 di+1 次加法。 */
            for (int di = 0; di < dh; ++di)
            {
                content_dot += Qc[(size_t)i * qk_width + hi * dh + di] * Kc[(size_t)j * qk_width + hi * dh + di];
            }
            for (int di = 0; di < dr; ++di)
            {
                rope_dot += Qr[(size_t)i * rope_width + hi * dr + di] * Kr[(size_t)j * dr + di];
            }
            scores[j] = (content_dot + rope_dot) * shape->softmax_scale;
        }
        /* QK 循环完成 -> 求 tmax；第 j 次的 tmax -> 第 j+1 次比较。 */
        for (int j = 0; j <= i; ++j)
        {
            tmax = fmaxf(tmax, scores[j]);
        }
        /* 最大值循环完成 -> 求 tsum；第 j 次的 tsum -> 第 j+1 次加法。 */
        for (int j = 0; j <= i; ++j)
        {
            scores[j] = expf(scores[j] - tmax);
            tsum += scores[j];
        }
        /* 每个概率只计算一次，所有 V 维度复用。 */
        for (int j = 0; j <= i; ++j)
        {
            scores[j] /= tsum;
        }
        /* 求和循环完成 -> PV；di 迭代间无依赖：各维单独求 acc，写不同的 O 元素。 */
        for (int di = 0; di < dv; ++di)
        {
            float acc = 0.f;
            /* 迭代间有依赖：第 j 次的 acc -> 第 j+1 次加法。 */
            for (int j = 0; j <= i; ++j)
            {
                acc += scores[j] * V[(size_t)j * v_width + hi * dv + di];
            }
            O[(size_t)i * v_width + hi * dv + di] = acc;
        }
    }
}

/* X/Y：[B,S,D]。cosv/sinv：[B,S,Dr/2]，已按各 token 的实际位置选好。
 * 两条位置分支使用同一张表；表可包含调用方提供的 YaRN 修正。
 * 所有输入、权重、工作区及输出互不重叠，缓冲区容量由调用方保证。
 * 不分配内存。成功返回 0；空指针或非法标量/形状返回 -1，不写输出。
 */
int mla_fp32(const float *X, const mla_weights *w, const mla_shape *p,
             const float *cosv, const float *sinv, mla_workspace *workspace, float *Y)
{
    if (!X || !w || !p || !cosv || !sinv || !workspace || !Y)
        return -1;
    if (p->B <= 0 || p->S <= 0 || p->D <= 0 || p->Dcq <= 0 || p->Dckv <= 0 || p->H <= 0 || p->Dh <= 0 || p->Dr <= 0 || (p->Dr & 1) || p->Dv <= 0 || p->Dh > INT_MAX - p->Dr || p->H > INT_MAX / (p->Dh + p->Dr) || p->H > INT_MAX / p->Dv || !isfinite(p->norm_eps) || p->norm_eps <= 0.f || !isfinite(p->softmax_scale) || p->softmax_scale <= 0.f)
        return -1;
    if (!w->Wdkv || !w->Wuk || !w->Wuv || !w->Wdq || !w->Wuq || !w->Wqr || !w->Wkr || !w->Wo || !w->q_gamma || !w->kv_gamma || !workspace->cq || !workspace->Ckv || !workspace->Qc || !workspace->Qr || !workspace->Kc || !workspace->Kr || !workspace->V || !workspace->heads || !workspace->scores)
        return -1;
    const int qk_width = p->H * p->Dh, rope_width = p->H * p->Dr;
    const int v_width = p->H * p->Dv;
    /* bi 间复用 scores：前 batch 的注意力读完 -> 后 batch 改写；各参数对象互不重叠。 */
    for (int bi = 0; bi < p->B; ++bi)
    {
        const size_t tok = (size_t)bi * p->S;
        const float *xb = X + tok * p->D;
        float *ckv = workspace->Ckv + tok * p->Dckv;
        float *cqb = workspace->cq + tok * p->Dcq;
        float *qc = workspace->Qc + tok * qk_width;
        float *qr = workspace->Qr + tok * rope_width;
        float *kc = workspace->Kc + tok * qk_width;
        float *kr = workspace->Kr + tok * p->Dr;
        float *vb = workspace->V + tok * v_width;
        float *heads = workspace->heads + tok * v_width;
        const float *cb = cosv + tok * (p->Dr / 2);
        const float *sb = sinv + tok * (p->Dr / 2);
        /* 第1段：KV 投影。下投影写 ckv -> RMSNorm -> K/V 上投影。
         * 两次上投影只读 ckv，彼此无结果依赖。
         */
        gemm_nn(p->S, p->Dckv, p->D, xb, p->D, w->Wdkv, p->Dckv, ckv, p->Dckv);
        rmsnorm_rows(ckv, w->kv_gamma, p->S, p->Dckv, p->norm_eps);
        gemm_nn(p->S, qk_width, p->Dckv, ckv, p->Dckv, w->Wuk, qk_width, kc, qk_width);
        gemm_nn(p->S, v_width, p->Dckv, ckv, p->Dckv, w->Wuv, v_width, vb, v_width);
        /* 第2段：Q 投影。下投影写 cqb -> RMSNorm -> 内容/位置上投影。
         * Q 投影与 K/V 投影无结果依赖；这里的 qr 尚未做位置旋转。
         */
        gemm_nn(p->S, p->Dcq, p->D, xb, p->D, w->Wdq, p->Dcq, cqb, p->Dcq);
        rmsnorm_rows(cqb, w->q_gamma, p->S, p->Dcq, p->norm_eps);
        gemm_nn(p->S, qk_width, p->Dcq, cqb, p->Dcq, w->Wuq, qk_width, qc, qk_width);
        gemm_nn(p->S, rope_width, p->Dcq, cqb, p->Dcq, w->Wqr, rope_width, qr, rope_width);
        /* 第3段：位置编码。Kr 直接来自 X，不能从归一化后的 Ckv 计算。
         * 对 qr/kr 分别做 RoPE；只在头间共享 Kr。
         */
        gemm_nn(p->S, p->Dr, p->D, xb, p->D, w->Wkr, p->Dr, kr, p->Dr);
        rope_rows(qr, cb, sb, p->S, p->H, p->Dr);
        rope_rows(kr, cb, sb, p->S, 1, p->Dr);
        /* 第4段：逐头注意力。Q/K/V 投影及位置旋转完成后，每头调用一次。
         * hi 间复用 scores，前 head 读完 -> 后 head 改写。
         */
        for (int hi = 0; hi < p->H; ++hi)
        {
            mla_attn_head(qc, qr, kc, kr, vb, heads, workspace->scores, p, hi);
        }
        /* 第5段：输出投影。各头已按 [token,head,dimension] 连续存放，
         * 直接完成拼接后的 Wo，写入 Y。
         */
        gemm_nn(p->S, p->D, v_width, heads, v_width, w->Wo, p->D, Y + tok * p->D, p->D);
    }
    return 0;
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用。
 * 修订 2026-11-12：默认示例形状调整为适配 4-UPT 对称切分的 S=16、D=64、H=4 配置。
 */
#ifndef AIHOT_NO_MAIN
int main(void)
{
    enum
    {
        batch = 1,
        seqlen = 16,
        dim = 64,
        q_rank = 24,
        kv_rank = 16,
        heads = 4,
        head_dim = 16,
        rope_dim = 8,
        value_dim = 12
    };
    mla_shape shape = {batch, seqlen, dim, q_rank, kv_rank, heads, head_dim,
                       rope_dim, value_dim, 1e-6f, 1.f / sqrtf((float)(head_dim + rope_dim))};
    float x[batch * seqlen * dim], wdkv[dim * kv_rank], wdq[dim * q_rank];
    float wuk[kv_rank * heads * head_dim], wuv[kv_rank * heads * value_dim];
    float wuq[q_rank * heads * head_dim], wqr[q_rank * heads * rope_dim];
    float wkr[dim * rope_dim], wo[heads * value_dim * dim];
    float q_gamma[q_rank], kv_gamma[kv_rank];
    float ckv[batch * seqlen * kv_rank], cq[batch * seqlen * q_rank];
    float kc[batch * seqlen * heads * head_dim], qc[batch * seqlen * heads * head_dim];
    float qr[batch * seqlen * heads * rope_dim], kr[batch * seqlen * rope_dim];
    float v[batch * seqlen * heads * value_dim], head_out[batch * seqlen * heads * value_dim];
    float cosv[batch * seqlen * rope_dim / 2], sinv[batch * seqlen * rope_dim / 2];
    float y[batch * seqlen * dim], scores[seqlen];
    mla_weights weights = {wdkv, wuk, wuv, wdq, wuq, wqr, wkr, wo, q_gamma, kv_gamma};
    mla_workspace workspace = {cq, ckv, qc, qr, kc, kr, v, head_out, scores};
    for (int i = 0; i < batch * seqlen * dim; ++i)
    {
        x[i] = (float)(i % 17 - 8) * 0.0625f;
    }
    for (int i = 0; i < dim * kv_rank; ++i)
    {
        wdkv[i] = (float)(i % 7 - 3) * 0.03125f;
    }
    for (int i = 0; i < dim * q_rank; ++i)
    {
        wdq[i] = (float)(i % 11 - 5) * 0.03125f;
    }
    for (int i = 0; i < kv_rank * heads * head_dim; ++i)
    {
        wuk[i] = (float)(i % 5 - 2) * 0.03125f;
    }
    for (int i = 0; i < kv_rank * heads * value_dim; ++i)
    {
        wuv[i] = (float)(i % 7 - 3) * 0.03125f;
    }
    for (int i = 0; i < q_rank * heads * head_dim; ++i)
    {
        wuq[i] = (float)(i % 11 - 5) * 0.03125f;
    }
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
    for (int t = 0; t < batch * seqlen; ++t)
    {
        for (int p = 0; p < rope_dim / 2; ++p)
        {
            const float angle = (float)(t % seqlen) * powf(10000.f, -(float)(2 * p) / rope_dim);
            cosv[t * (rope_dim / 2) + p] = cosf(angle);
            sinv[t * (rope_dim / 2) + p] = sinf(angle);
        }
    }
    if (mla_fp32(x, &weights, &shape, cosv, sinv, &workspace, y) != 0)
        return 1;
    printf("mla_fp32: causal prefill B=%d S=%d D=%d H=%d Dh=%d Dr=%d Dv=%d y[0]=%.9g\n",
           batch, seqlen, dim, heads, head_dim, rope_dim, value_dim, y[0]);
    return 0;
}
#endif
