/* ah33_mha_decode：标准FP32参考与用户指定保留的冻结整数入口。
 * FP16/BF16后续以独立精度后缀加入；当前main调用FP32。
 * 修订 2026-11-02：合并为单一C文件，mha_decode和mha_decode_readable为两份独立冻结整数入口，保留原函数体。
 */
#include <stdint.h>
#include <math.h>
#include <stdio.h>

/* MHA Decode 的标准 FP32 参考：当前 token 的 Q/K/V、缓存追加、Softmax、PV、Wo。
 * K/V 按 [head][kv_max][head_dim] 保存，历史有效槽为 0..kv_len-1。
 * 本次仅写槽 kv_len，并使用历史和当前 token；调用后由调用方增加有效长度。
 * score_scale 由调用方提供；当前 head_dim=16 时为 1/sqrt(16)=0.25。
 * 数值数据全程 FP32，整数只用于形状和索引；工作数组为逻辑临时对象。
 * 合法参数：0<=kv_len<kv_max，num_heads>0，d_model>0 且可被 num_heads 整除；数组互不重叠。
 * 同文件保留冻结整数入口；UPU既有整数验收不切换到FP32。
 * 修订 2026-11-02：新增独立 FP32 算子函数及初始化、调用入口。
 */

void mha_decode_fp32(const float *x, const float *wq, const float *wk,
    const float *wv, const float *wo, float *k_cache,
    float *v_cache, float *y, int d_model, int num_heads,
    int kv_max, int kv_len, float score_scale) {
  const int head_dim = d_model / num_heads, total_kv = kv_len + 1;
  float q[d_model], attn[d_model], scores[total_kv];

  /* j 迭代间无依赖：各输出单独求 aq/ak/av，写 q 及当前 token 的缓存槽。 */
  for (int j = 0; j < d_model; ++j) {
    float aq = 0.f, ak = 0.f, av = 0.f;
    /* 迭代间有依赖：第 i 次的 aq/ak/av -> 第 i+1 次各自的加法；三路互不依赖。 */
    for (int i = 0; i < d_model; ++i) {
      aq += x[i] * wq[i * d_model + j];
      ak += x[i] * wk[i * d_model + j];
      av += x[i] * wv[i * d_model + j];
    }
    const int ci = ((j / head_dim) * kv_max + kv_len) * head_dim + j % head_dim;
    q[j] = aq;
    k_cache[ci] = ak;
    v_cache[ci] = av;
  }

  /* Q/K 投影完成 -> QK；h 间复用 scores，前 head 的 PV 读完 -> 后 head 覆盖。 */
  for (int h = 0; h < num_heads; ++h) {
    float max_score = -INFINITY, sum = 0.f;
    /* n 迭代间有依赖：第 n 次的 max_score -> 第 n+1 次最大值比较。 */
    for (int n = 0; n < total_kv; ++n) {
      float dot = 0.f;
      /* 迭代间有依赖：第 d 次的 dot -> 第 d+1 次加法。 */
      for (int d = 0; d < head_dim; ++d) {
        dot += q[h * head_dim + d] * k_cache[(h * kv_max + n) * head_dim + d];
      }
      scores[n] = dot * score_scale;
      max_score = fmaxf(max_score, scores[n]);
    }
    /* QK/最大值循环完成 -> exp/求和；第 n 次的 sum -> 第 n+1 次加法。 */
    for (int n = 0; n < total_kv; ++n) {
      scores[n] = expf(scores[n] - max_score);
      sum += scores[n];
    }
    /* 求和完成 -> 归一化；n 迭代间无依赖，只读最终 sum，分别改写 scores[n]。 */
    for (int n = 0; n < total_kv; ++n) {
      scores[n] /= sum;
    }
    /* 归一化完成 -> PV；d 迭代间无依赖，各自求 acc，写不同的 attn 元素。 */
    for (int d = 0; d < head_dim; ++d) {
      float acc = 0.f;
      /* 迭代间有依赖：第 n 次的 acc -> 第 n+1 次加法。 */
      for (int n = 0; n < total_kv; ++n) {
        acc += scores[n] * v_cache[(h * kv_max + n) * head_dim + d];
      }
      attn[h * head_dim + d] = acc;
    }
  }

  /* PV 写完各 head 的 attn -> Wo；j 迭代间无依赖，各输出单独求 acc。 */
  for (int j = 0; j < d_model; ++j) {
    float acc = 0.f;
    /* 迭代间有依赖：第 i 次的 acc -> 第 i+1 次加法。 */
    for (int i = 0; i < d_model; ++i) {
      acc += attn[i] * wo[i * d_model + j];
    }
    y[j] = acc;
  }
}

/* 冻结整数接口：以下数值合同与FP32不同，旧UPU checker继续调用这些入口。 */
/*
 * MHA Decode：供编码 AI 使用的处理后 C。
 * 来源：../../l2/06_MHA_decode/l2_MHA_decode.c，原文件及修订记录保留。
 * 业务阅读入口：同文件mha_decode_readable；两份函数采用同一整数语义。
 * 一个 mha_decode 按原顺序完成全流程，保留中间结果及原数组容量。
 * 固定参数、派生跨度和数组容量集中列在入口前，数组按行优先展开。
 * score_work 等数组容量128字、有效16字；max_score/sum容量4字、有效2字。
 * 本次各逻辑对象互不重叠；未访问的容量尾部及非当前缓存槽保持原值。
 * QKV/QK 使用 uint32_t 回绕；QK 完成后逻辑右移2位，再转为 int32_t。
 * signed 运算须无溢出，sum 非零，禁止 INT32_MIN/-1；除法向零截断。
 * 待明确的量化尺度、V/Wo 高位转 signed 合同沿原例保留，不增加饱和或近似。
 * delta >> 0 是整数占位计算，不是浮点 EXP/Softmax。
 * 本文件交3.2构图及后续编码，不包含物理 bank、tile 或硬件时序。
 */

/* 固定业务参数。改变参数组合须同步阅读版及用例合同。 */
enum {
  MHA_D_MODEL = 32,
  MHA_NUM_HEADS = 2,
  MHA_HEAD_DIM = MHA_D_MODEL / MHA_NUM_HEADS,
  MHA_KV_MAX = 32,
  MHA_KV_LEN = 7,
  MHA_TOTAL_KV = MHA_KV_LEN + 1,
  MHA_SCALE_SHIFT = 2,

  /* 行优先逻辑布局；这些跨度不是物理 bank 分配。 */
  MHA_WEIGHT_WORDS = MHA_D_MODEL * MHA_D_MODEL,
  MHA_CACHE_HEAD_STRIDE = MHA_KV_MAX * MHA_HEAD_DIM,
  MHA_CACHE_WORDS = MHA_NUM_HEADS * MHA_CACHE_HEAD_STRIDE,
  MHA_SCORE_HEAD_STRIDE = MHA_TOTAL_KV,

  /* 沿用原接口容量，循环仅访问本次有效范围。 */
  MHA_SCORE_CAPACITY = 128,
  MHA_HEAD_CAPACITY = 4
};

void mha_decode(
    const uint32_t x[MHA_D_MODEL],
    const uint32_t wq[MHA_WEIGHT_WORDS],
    const uint32_t wk[MHA_WEIGHT_WORDS],
    const uint32_t wv[MHA_WEIGHT_WORDS],
    const uint32_t wo[MHA_WEIGHT_WORDS],
    uint32_t k_cache[MHA_CACHE_WORDS],
    uint32_t v_cache[MHA_CACHE_WORDS],
    uint32_t q[MHA_D_MODEL],
    int32_t scaled_score[MHA_SCORE_CAPACITY],
    int32_t max_score[MHA_HEAD_CAPACITY],
    int32_t score_work[MHA_SCORE_CAPACITY],
    int32_t sum[MHA_HEAD_CAPACITY],
    int32_t normalized_score[MHA_SCORE_CAPACITY],
    int32_t attn_out[MHA_D_MODEL],
    int32_t y[MHA_D_MODEL]) {
  /* 按 j 顺序完成 Q，再直接提交当前 token 的 K、V。
   * j 迭代间无依赖，各输出单独求 acc，写 q[j]。
   */
  for (int32_t j = 0; j < MHA_D_MODEL; ++j) {
    uint32_t acc = 0;
    /* 迭代间有依赖：第 i 次的 acc -> 第 i+1 次加法。 */
    for (int32_t i = 0; i < MHA_D_MODEL; ++i) {
      acc += x[i] * wq[i * MHA_D_MODEL + j];
    }
    q[j] = acc;
  }

  /* K 投影：j 迭代间无依赖，分别写当前缓存槽；与 Q 投影无结果依赖。 */
  for (int32_t j = 0; j < MHA_D_MODEL; ++j) {
    uint32_t acc = 0;
    int32_t cache_index = (j / MHA_HEAD_DIM) * MHA_CACHE_HEAD_STRIDE
        + MHA_KV_LEN * MHA_HEAD_DIM + j % MHA_HEAD_DIM;
    /* 迭代间有依赖：第 i 次的 acc -> 第 i+1 次加法。 */
    for (int32_t i = 0; i < MHA_D_MODEL; ++i) {
      acc += x[i] * wk[i * MHA_D_MODEL + j];
    }
    k_cache[cache_index] = acc;
  }

  /* V 投影：j 迭代间无依赖，分别写当前缓存槽；与 Q/K 投影无结果依赖。 */
  for (int32_t j = 0; j < MHA_D_MODEL; ++j) {
    uint32_t acc = 0;
    int32_t cache_index = (j / MHA_HEAD_DIM) * MHA_CACHE_HEAD_STRIDE
        + MHA_KV_LEN * MHA_HEAD_DIM + j % MHA_HEAD_DIM;
    /* 迭代间有依赖：第 i 次的 acc -> 第 i+1 次加法。 */
    for (int32_t i = 0; i < MHA_D_MODEL; ++i) {
      acc += x[i] * wv[i * MHA_D_MODEL + j];
    }
    v_cache[cache_index] = acc;
  }

  /* QK/scale/max：每个 head 先形成全部 score，再求 max。
   * Q/K 投影完成 -> 本阶段；h 迭代间无依赖，各 head 写各自分区。
   */
  for (int32_t h = 0; h < MHA_NUM_HEADS; ++h) {
    int32_t score_base = h * MHA_SCORE_HEAD_STRIDE;
    /* n 迭代间无依赖：各 key 单独求 acc，写 scaled_score[score_base+n]。 */
    for (int32_t n = 0; n < MHA_TOTAL_KV; ++n) {
      uint32_t acc = 0;
      /* 迭代间有依赖：第 d 次的 acc -> 第 d+1 次加法。 */
      for (int32_t d = 0; d < MHA_HEAD_DIM; ++d) {
        acc += q[h * MHA_HEAD_DIM + d]
            * k_cache[h * MHA_CACHE_HEAD_STRIDE + n * MHA_HEAD_DIM + d];
      }
      scaled_score[score_base + n] = (int32_t)(acc >> MHA_SCALE_SHIFT);
    }

    /* 得分循环完成 -> 最大值扫描；第 n 次的 max_score[h] -> 第 n+1 次比较。 */
    max_score[h] = scaled_score[score_base];
    for (int32_t n = 0; n < MHA_TOTAL_KV; ++n) {
      if (scaled_score[score_base + n] > max_score[h]) {
        max_score[h] = scaled_score[score_base + n];
      }
    }
  }

  /* delta/sum：EXP 沿用 delta >> 0 的整数占位语义。
   * 最大值扫描完成 -> 本阶段；h 迭代间无依赖，各 head 分别求 sum。
   */
  for (int32_t h = 0; h < MHA_NUM_HEADS; ++h) {
    sum[h] = 0;
    /* 迭代间有依赖：第 n 次的 sum[h] -> 第 n+1 次加法；只读最终 max_score[h]。 */
    for (int32_t n = 0; n < MHA_TOTAL_KV; ++n) {
      int32_t index = h * MHA_SCORE_HEAD_STRIDE + n;
      int32_t delta = scaled_score[index] - max_score[h];
      score_work[index] = delta >> 0;
      sum[h] += score_work[index];
    }
  }

  /* normalize：每个 head 使用自己的完整 sum，保留逐项 signed 除法。
   * 求和完成 -> 本阶段；h/n 迭代间无依赖，各项只读所属 head 的最终 sum。
   */
  for (int32_t h = 0; h < MHA_NUM_HEADS; ++h) {
    for (int32_t n = 0; n < MHA_TOTAL_KV; ++n) {
      int32_t index = h * MHA_SCORE_HEAD_STRIDE + n;
      normalized_score[index] = score_work[index] / sum[h];
    }
  }

  /* PV：按 token 顺序累加，形成完整的 attn_out。
   * 归一化及 V 投影完成 -> PV；h/d 迭代间无依赖，各输出单独求 acc。
   */
  for (int32_t h = 0; h < MHA_NUM_HEADS; ++h) {
    for (int32_t d = 0; d < MHA_HEAD_DIM; ++d) {
      int32_t acc = 0;
      /* 迭代间有依赖：第 n 次的 acc -> 第 n+1 次加法。 */
      for (int32_t n = 0; n < MHA_TOTAL_KV; ++n) {
        acc += normalized_score[h * MHA_SCORE_HEAD_STRIDE + n]
            * (int32_t)v_cache[h * MHA_CACHE_HEAD_STRIDE
            + n * MHA_HEAD_DIM + d];
      }
      attn_out[h * MHA_HEAD_DIM + d] = acc;
    }
  }

  /* 完整 attn_out 形成后，按 j 顺序计算 Wo 投影。
   * j 迭代间无依赖，各输出单独求 acc。
   */
  for (int32_t j = 0; j < MHA_D_MODEL; ++j) {
    int32_t acc = 0;
    /* 迭代间有依赖：第 i 次的 acc -> 第 i+1 次加法。 */
    for (int32_t i = 0; i < MHA_D_MODEL; ++i) {
      acc += attn_out[i] * (int32_t)wo[i * MHA_D_MODEL + j];
    }
    y[j] = acc;
  }
}

/*
 * MHA Decode：供人阅读的整数业务 C。
 * 与同文件mha_decode表达同一计算；本入口保留多维业务表达。
 * 原整数来源：../../l2/06_MHA_decode/l2_MHA_decode.c，原修订记录仍在来源文件。
 *
 * 一次处理一个 token：
 *   x -> Q/K/V投影及缓存更新 -> QK/scale/max
 *     -> delta/sum -> 整数归一化 -> P×V -> Wo投影 -> y。
 * 每个阶段先处理head 0，再处理head 1，保留编码版的阶段与提交顺序。
 *
 * 数值约定：
 *   QKV/QK乘加使用uint32_t，每步保留低32位；QK完成后逻辑右移2位。
 *   delta >> 0保留整数占位语义；除法向零截断，不是浮点Softmax。
 *   signed减法、乘法、累加及商须可表示，sum非零，禁止INT32_MIN/-1。
 *   V/Wo高位转signed的未闭合约定沿用3.0，不增加饱和或近似。
 *
 * 下面用多维数组显示逻辑形状，所有参数对象互不重叠。
 * 中间结果仍由调用方取得；score数组各访问16字，max_score/sum各访问2字。
 * 调用方保留的128字/4字容量尾部以及缓存非当前槽均不读写。
 */

enum {
  D_MODEL = 32,
  NUM_HEADS = 2,
  HEAD_DIM = D_MODEL / NUM_HEADS,
  KV_MAX = 32,
  KV_LEN = 7,
  TOTAL_KV = KV_LEN + 1,
  SCALE_SHIFT = 2
};

void mha_decode_readable(
    /* 当前token和四份权重。 */
    const uint32_t x[D_MODEL],
    const uint32_t Wq[D_MODEL][D_MODEL],
    const uint32_t Wk[D_MODEL][D_MODEL],
    const uint32_t Wv[D_MODEL][D_MODEL],
    const uint32_t Wo[D_MODEL][D_MODEL],

    /* 持久缓存：[head][token][head内维度]，本次只更新token 7。 */
    uint32_t k_cache[NUM_HEADS][KV_MAX][HEAD_DIM],
    uint32_t v_cache[NUM_HEADS][KV_MAX][HEAD_DIM],

    /* 保留各阶段中间结果，便于与编码版逐项核对。 */
    uint32_t q[D_MODEL],
    int32_t scaled_score[NUM_HEADS][TOTAL_KV],
    int32_t max_score[NUM_HEADS],
    int32_t score_work[NUM_HEADS][TOTAL_KV],
    int32_t sum[NUM_HEADS],
    int32_t normalized_score[NUM_HEADS][TOTAL_KV],
    int32_t attn_out[D_MODEL],

    /* 最终输出。 */
    int32_t y[D_MODEL]) {
  /* ========================================================
   * 1. Q / K / V投影及缓存更新
   *
   * x[32] × W[32][32] -> 32个投影结果。
   * 先完成q，再写当前K，最后写当前V，三个循环的输出顺序一致。
   * 历史token为0～6；写入token 7后，本次使用token 0～7。
   * ======================================================== */

  /* 1.1 q = x × Wq，结果按完整32维向量保存；j 迭代间无依赖。 */
  for (int j = 0; j < D_MODEL; ++j) {
    uint32_t q_acc = 0;

    /* 迭代间有依赖：第 i 次的 q_acc -> 第 i+1 次加法。 */
    for (int i = 0; i < D_MODEL; ++i) {
      q_acc += x[i] * Wq[i][j];
    }

    q[j] = q_acc;
  }

  /* 1.2 x × Wk直接写入各head当前槽，不另建k_new数组。
   * h/d 迭代间无依赖，分别写当前槽；与 Q 投影无结果依赖。
   */
  for (int h = 0; h < NUM_HEADS; ++h) {
    for (int d = 0; d < HEAD_DIM; ++d) {
      int j = h * HEAD_DIM + d;
      uint32_t k_acc = 0;

      /* 迭代间有依赖：第 i 次的 k_acc -> 第 i+1 次加法。 */
      for (int i = 0; i < D_MODEL; ++i) {
        k_acc += x[i] * Wk[i][j];
      }

      k_cache[h][KV_LEN][d] = k_acc;
    }
  }

  /* 1.3 x × Wv直接写入各head当前槽，其他缓存槽保持原值。
   * h/d 迭代间无依赖，分别写当前槽；与 Q/K 投影无结果依赖。
   */
  for (int h = 0; h < NUM_HEADS; ++h) {
    for (int d = 0; d < HEAD_DIM; ++d) {
      int j = h * HEAD_DIM + d;
      uint32_t v_acc = 0;

      /* 迭代间有依赖：第 i 次的 v_acc -> 第 i+1 次加法。 */
      for (int i = 0; i < D_MODEL; ++i) {
        v_acc += x[i] * Wv[i][j];
      }

      v_cache[h][KV_LEN][d] = v_acc;
    }
  }

  /* ========================================================
   * 2. 每个head的QK点积、缩放和最大值
   *
   * q_head[16] × K_head[8][16]的转置 -> scaled_score[h][8]。
   * 每个score沿16维累加；先完成全部8项，再扫描该head的max。
   * ======================================================== */
  /* Q/K 投影完成 -> QK；h 迭代间无依赖，各 head 使用各自的得分分区。 */
  for (int h = 0; h < NUM_HEADS; ++h) {
    /* n 迭代间无依赖：各 key 单独求 qk_acc，写 scaled_score[h][n]。 */
    for (int n = 0; n < TOTAL_KV; ++n) {
      uint32_t qk_acc = 0;

      /* 迭代间有依赖：第 d 次的 qk_acc -> 第 d+1 次加法。 */
      for (int d = 0; d < HEAD_DIM; ++d) {
        qk_acc += q[h * HEAD_DIM + d] * k_cache[h][n][d];
      }

      scaled_score[h][n] = (int32_t)(qk_acc >> SCALE_SHIFT);
    }

    /* 得分循环完成 -> 最大值扫描；第 n 次的 max_score[h] -> 第 n+1 次比较。 */
    max_score[h] = scaled_score[h][0];
    for (int n = 0; n < TOTAL_KV; ++n) {
      if (scaled_score[h][n] > max_score[h]) {
        max_score[h] = scaled_score[h][n];
      }
    }
  }

  /* ========================================================
   * 3. 减去最终max，形成score_work并求最终sum
   *
   * delta[n] = scaled_score[h][n] - max_score[h]。
   * score_work[h][n] = delta[n] >> 0；此处保留整数占位计算。
   * 两个head各自累加8项，互不共用max或sum。
   * ======================================================== */
  /* 最大值扫描完成 -> 本阶段；h 迭代间无依赖，各 head 分别求 sum。 */
  for (int h = 0; h < NUM_HEADS; ++h) {
    sum[h] = 0;

    /* 迭代间有依赖：第 n 次的 sum[h] -> 第 n+1 次加法；只读最终 max_score[h]。 */
    for (int n = 0; n < TOTAL_KV; ++n) {
      int32_t delta = scaled_score[h][n] - max_score[h];
      score_work[h][n] = delta >> 0;
      sum[h] += score_work[h][n];
    }
  }

  /* ========================================================
   * 4. 整数归一化
   *
   * P[h][n] = score_work[h][n] / sum[h]，即normalized_score。
   * 所有项使用所属head的最终sum；整数除法向零截断。
   * ======================================================== */
  /* 求和完成 -> 归一化；h/n 迭代间无依赖，各项只读所属 head 的最终 sum。 */
  for (int h = 0; h < NUM_HEADS; ++h) {
    for (int n = 0; n < TOTAL_KV; ++n) {
      normalized_score[h][n] = score_work[h][n] / sum[h];
    }
  }

  /* ========================================================
   * 5. P × V，直接形成拼接后的attn_out
   *
   * P_head[8] × V_head[8][16] -> head_out[16]。
   * 每个输出沿8个token累加；head 0写前16维，head 1写后16维。
   * ======================================================== */
  /* 归一化及 V 投影完成 -> PV；h/d 迭代间无依赖，各输出单独求 pv_acc。 */
  for (int h = 0; h < NUM_HEADS; ++h) {
    for (int d = 0; d < HEAD_DIM; ++d) {
      int32_t pv_acc = 0;

      /* 迭代间有依赖：第 n 次的 pv_acc -> 第 n+1 次加法。 */
      for (int n = 0; n < TOTAL_KV; ++n) {
        pv_acc += normalized_score[h][n] * (int32_t)v_cache[h][n][d];
      }

      attn_out[h * HEAD_DIM + d] = pv_acc;
    }
  }

  /* ========================================================
   * 6. 输出投影
   *
   * attn_out[32] × Wo[32][32] -> y[32]。
   * 两个head的输出均形成后，按j顺序计算每个y。
   * ======================================================== */
  /* j 迭代间无依赖：各输出单独求 y_acc。 */
  for (int j = 0; j < D_MODEL; ++j) {
    int32_t y_acc = 0;

    /* 迭代间有依赖：第 i 次的 y_acc -> 第 i+1 次加法。 */
    for (int i = 0; i < D_MODEL; ++i) {
      y_acc += attn_out[i] * (int32_t)Wo[i][j];
    }

    y[j] = y_acc;
  }
}

#ifndef AIHOT_NO_MAIN
int main(void) {
  const int d_model = 32, num_heads = 2, kv_max = 32, kv_len = 7;
  const int head_dim = d_model / num_heads;
  const float score_scale = 0.25f;
  float x[d_model], y[d_model];
  float wq[d_model * d_model], wk[d_model * d_model];
  float wv[d_model * d_model], wo[d_model * d_model];
  float k_cache[num_heads * kv_max * head_dim], v_cache[num_heads * kv_max * head_dim];

  for (int i = 0; i < d_model; ++i) {
    x[i] = (float)(i % 19 - 9) * 0.0625f;
  }
  for (int i = 0; i < d_model * d_model; ++i) {
    wq[i] = (float)(i % 7 - 3) * 0.03125f;
    wk[i] = (float)(i % 11 - 5) * 0.03125f;
    wv[i] = (float)(i % 13 - 6) * 0.03125f;
    wo[i] = (float)(i % 5 - 2) * 0.03125f;
  }
  for (int i = 0; i < num_heads * kv_max * head_dim; ++i) {
    k_cache[i] = (float)(i % 17 - 8) * 0.0625f;
    v_cache[i] = (float)(i % 23 - 11) * 0.0625f;
  }

  mha_decode_fp32(x, wq, wk, wv, wo, k_cache, v_cache, y,
      d_model, num_heads, kv_max, kv_len, score_scale);
  printf("mha_decode_fp32: total_kv=%d, d_model=%d, heads=%d, y[0]=%.9g\n",
      kv_len + 1, d_model, num_heads, y[0]);
  return 0;
}
#endif
