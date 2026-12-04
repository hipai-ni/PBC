/* ah27_mha_prefill：标准FP32参考与用户指定保留的冻结整数入口。
 * FP16/BF16后续以独立精度后缀加入；当前main调用FP32。
 * 修订 2026-11-02：合并为单一C文件，mha_prefill为冻结整数入口，保留原函数体。
 */
#include <stdint.h>
#include <math.h>
#include <stdio.h>

/* MHA Prefill 的标准 FP32 参考：Q/K/V 投影、因果 Softmax、PV、Wo。
 * K/V 按 [head][kv_max][head_dim] 保存，仅更新槽 0..seq_len-1。
 * score_scale 由调用方提供；当前 head_dim=16 时为 1/sqrt(16)=0.25。
 * 数值数据全程 FP32，整数只用于形状和索引；工作数组为逻辑临时对象。
 * 合法参数：0<seq_len<=kv_max，num_heads>0，d_model>0 且可被 num_heads 整除；数组互不重叠。
 * 同文件保留冻结整数入口；UPU既有整数验收不切换到FP32。
 * 修订 2026-11-02：新增独立 FP32 算子函数及初始化、调用入口。
 */

void mha_prefill_fp32(const float *x, const float *wq, const float *wk,
    const float *wv, const float *wo, float *k_cache,
    float *v_cache, float *y, int seq_len, int d_model,
    int num_heads, int kv_max, float score_scale) {
  const int head_dim = d_model / num_heads;
  float q[seq_len * d_model], attn[seq_len * d_model], scores[seq_len];

  /* m/j 迭代间无依赖：各输出单独求 aq/ak/av，写 q 及对应的缓存槽。 */
  for (int m = 0; m < seq_len; ++m) {
    for (int j = 0; j < d_model; ++j) {
      float aq = 0.f, ak = 0.f, av = 0.f;
      /* 迭代间有依赖：第 i 次的 aq/ak/av -> 第 i+1 次各自的加法；三路互不依赖。 */
      for (int i = 0; i < d_model; ++i) {
        const float xi = x[m * d_model + i];
        aq += xi * wq[i * d_model + j];
        ak += xi * wk[i * d_model + j];
        av += xi * wv[i * d_model + j];
      }
      const int ci = ((j / head_dim) * kv_max + m) * head_dim + j % head_dim;
      q[m * d_model + j] = aq;
      k_cache[ci] = ak;
      v_cache[ci] = av;
    }
  }

  /* Q/K 投影完成 -> QK；m/h 间复用 scores，前一次 PV 读完 -> 后一次覆盖。 */
  for (int m = 0; m < seq_len; ++m) {
    for (int h = 0; h < num_heads; ++h) {
      float max_score = -INFINITY, sum = 0.f;
      /* n 迭代间有依赖：第 n 次的 max_score -> 第 n+1 次最大值比较。 */
      for (int n = 0; n <= m; ++n) {
        float dot = 0.f;
        /* 迭代间有依赖：第 d 次的 dot -> 第 d+1 次加法。 */
        for (int d = 0; d < head_dim; ++d) {
          dot += q[m * d_model + h * head_dim + d]
              * k_cache[(h * kv_max + n) * head_dim + d];
        }
        scores[n] = dot * score_scale;
        max_score = fmaxf(max_score, scores[n]);
      }
      /* QK/最大值循环完成 -> exp/求和；第 n 次的 sum -> 第 n+1 次加法。 */
      for (int n = 0; n <= m; ++n) {
        scores[n] = expf(scores[n] - max_score);
        sum += scores[n];
      }
      /* 求和完成 -> 归一化；n 迭代间无依赖，只读最终 sum，分别改写 scores[n]。 */
      for (int n = 0; n <= m; ++n) {
        scores[n] /= sum;
      }
      /* 归一化完成 -> PV；d 迭代间无依赖，各自求 acc，写不同的 attn 元素。 */
      for (int d = 0; d < head_dim; ++d) {
        float acc = 0.f;
        /* 迭代间有依赖：第 n 次的 acc -> 第 n+1 次加法。 */
        for (int n = 0; n <= m; ++n) {
          acc += scores[n] * v_cache[(h * kv_max + n) * head_dim + d];
        }
        attn[m * d_model + h * head_dim + d] = acc;
      }
    }
  }

  /* PV 写完本行 attn -> Wo；m/j 迭代间无依赖，各输出单独求 acc。 */
  for (int m = 0; m < seq_len; ++m) {
    for (int j = 0; j < d_model; ++j) {
      float acc = 0.f;
      /* 迭代间有依赖：第 i 次的 acc -> 第 i+1 次加法。 */
      for (int i = 0; i < d_model; ++i) {
        acc += attn[m * d_model + i] * wo[i * d_model + j];
      }
      y[m * d_model + j] = acc;
    }
  }
}

/* 冻结整数接口：以下数值合同与FP32不同，旧UPU checker继续调用这些入口。 */
/*
 * MHA Prefill：因果访问结构的整数业务 C，EXP 暂用单次相等比较占位。
 * 单条序列一次处理 8 个 token；query m 只访问 key 0..m，包含当前位置。
 * 流程：Q/K/V 投影 -> QK/scale/max -> delta/比较占位/sum -> 整数归一化 -> PV -> Wo。
 *
 * 临时尺度约定（2026-10-28）：保留 P=(score_work<<3)/sum 及 sum→除法→P 计算链，
 * 仅省掉 PV 输出处的除 8，直接写 attn_out=acc；attn_out 和 y 保留 8 倍概率尺度。
 * TODO（恢复尺度）：将第 5 阶段赋值改回 acc / MHA_PROB_ONE，并同步更新本说明。
 *
 * 参数参考 Decode：D_MODEL=32、NUM_HEADS=2、HEAD_DIM=16、KV_MAX=32。
 * Prefill 的 query/key 数均为 8；K/V 写入缓存槽 0..7，槽 8..31 保持原值。
 * 本用例独立运行；本轮不要求与 Decode 衔接。
 *
 * QKV/QK 使用 uint32_t 乘加，每步保留低 32 位；QK 完成后逻辑右移 2 位。
 * score_work = (delta == 0) 是一次 EQU 比较占位，不近似或对齐 EXP 真值。
 * 有效最大项权重为 1，其余为 0；sum 是本行并列最大项数，范围 1..m+1。
 * max/sum/P/PV 均只使用本行有效前缀；被屏蔽的 score/work/P 明确写 0。
 * 这些 0 只是无效位置的输出填充值，不作为有效 score 参与 max/sum。
 * P 用 8 表示概率 1，P=(score_work<<3)/sum；本行至少一项 P 非零。
 * 除法向零截断，不修正概率尾差；PV 累加后不回缩，直接交给 Wo。
 * 首行自然得到 work=1、sum=1、P=8；全相等行也可执行，不需除零回退。
 * 调用前须确认 signed 减法、PV/Wo 乘法、累加前缀和商均可表示，
 * 且不存在 INT32_MIN / -1；PV/Wo 的乘积及累加须包含保留 8 倍尺度的影响。
 * V/Wo 转 int32_t 的约定沿用 Decode；所有参数数组互不重叠。
 * 本函数不增加饱和、除零回退或输入修复。当前仅保留最大项，不是标准 Softmax；
 * 并列最大项按上述整数尺度分配权重，PV 不保证等价于选择单个 V 行。
 * TODO：未来整数 EXP 实装后替换比较占位，并重新约定输出尺度和归一化。
 * 工作数组由调用方提供，用多维下标表达逻辑形状，不包含物理存储部署。
 *
 * Revision:
 *   r0p0 / 2026-10-20 / ym+gpt-6-astra：按 Decode 参数新增整数 Prefill。
 *   r0p1 / 2026-10-28 / ym+gpt-6-astra：改为因果前缀，清零屏蔽项，首行 P=1；EXP 占位不变。
 *   r0p2 / 2026-10-28 / ym+gpt-6-astra：EXP 用单次 EQU 占位，P 用 8 表示 1，PV 回缩同一尺度。
 *   r0p3 / 2026-10-28 / ym+gpt-6-astra：保留 sum→除法→P，仅省掉 PV 除 8，保留输出尺度及恢复说明。
 */

enum {
  MHA_D_MODEL = 32,
  MHA_NUM_HEADS = 2,
  MHA_HEAD_DIM = MHA_D_MODEL / MHA_NUM_HEADS,
  MHA_SEQ_LEN = 8,
  MHA_KV_MAX = 32,
  MHA_SCALE_SHIFT = 2,
  MHA_PROB_SHIFT = 3,
  MHA_PROB_ONE = 1 << MHA_PROB_SHIFT
};

void mha_prefill(
    const uint32_t x[MHA_SEQ_LEN][MHA_D_MODEL],
    const uint32_t wq[MHA_D_MODEL][MHA_D_MODEL],
    const uint32_t wk[MHA_D_MODEL][MHA_D_MODEL],
    const uint32_t wv[MHA_D_MODEL][MHA_D_MODEL],
    const uint32_t wo[MHA_D_MODEL][MHA_D_MODEL],
    uint32_t k_cache[MHA_NUM_HEADS][MHA_KV_MAX][MHA_HEAD_DIM],
    uint32_t v_cache[MHA_NUM_HEADS][MHA_KV_MAX][MHA_HEAD_DIM],
    uint32_t q[MHA_SEQ_LEN][MHA_D_MODEL],
    int32_t scaled_score[MHA_SEQ_LEN][MHA_NUM_HEADS][MHA_SEQ_LEN],
    int32_t max_score[MHA_SEQ_LEN][MHA_NUM_HEADS],
    int32_t score_work[MHA_SEQ_LEN][MHA_NUM_HEADS][MHA_SEQ_LEN],
    int32_t sum[MHA_SEQ_LEN][MHA_NUM_HEADS],
    int32_t normalized_score[MHA_SEQ_LEN][MHA_NUM_HEADS][MHA_SEQ_LEN],
    int32_t attn_out[MHA_SEQ_LEN][MHA_D_MODEL],
    int32_t y[MHA_SEQ_LEN][MHA_D_MODEL]) {
  /* 1. Q/K/V 投影：X[8][32] × W[32][32]；K/V 按 [head][token][d] 保存。
   * m/j 迭代间无依赖：各输出单独求 acc，写 q[m][j]。
   */
  for (int m = 0; m < MHA_SEQ_LEN; ++m) {
    for (int j = 0; j < MHA_D_MODEL; ++j) {
      uint32_t acc = 0;
      /* 迭代间有依赖：第 i 次的 acc -> 第 i+1 次加法。 */
      for (int i = 0; i < MHA_D_MODEL; ++i) {
        acc += x[m][i] * wq[i][j];
      }
      q[m][j] = acc;
    }
  }

  /* K 投影：h/n/d 迭代间无依赖，分别写 k_cache；与 Q 投影无结果依赖。 */
  for (int h = 0; h < MHA_NUM_HEADS; ++h) {
    for (int n = 0; n < MHA_SEQ_LEN; ++n) {
      for (int d = 0; d < MHA_HEAD_DIM; ++d) {
        int j = h * MHA_HEAD_DIM + d;
        uint32_t acc = 0;
        /* 迭代间有依赖：第 i 次的 acc -> 第 i+1 次加法。 */
        for (int i = 0; i < MHA_D_MODEL; ++i) {
          acc += x[n][i] * wk[i][j];
        }
        k_cache[h][n][d] = acc;
      }
    }
  }

  /* V 投影：h/n/d 迭代间无依赖，分别写 v_cache；与 Q/K 投影无结果依赖。 */
  for (int h = 0; h < MHA_NUM_HEADS; ++h) {
    for (int n = 0; n < MHA_SEQ_LEN; ++n) {
      for (int d = 0; d < MHA_HEAD_DIM; ++d) {
        int j = h * MHA_HEAD_DIM + d;
        uint32_t acc = 0;
        /* 迭代间有依赖：第 i 次的 acc -> 第 i+1 次加法。 */
        for (int i = 0; i < MHA_D_MODEL; ++i) {
          acc += x[n][i] * wv[i][j];
        }
        v_cache[h][n][d] = acc;
      }
    }
  }

  /* 2. QK/scale/max：query m 只生成 key 0..m 的得分，并在有效前缀中求 max。
   * Q/K 投影完成 -> 本阶段；m/h 迭代间无依赖，各行分别求 max_score。
   */
  for (int m = 0; m < MHA_SEQ_LEN; ++m) {
    for (int h = 0; h < MHA_NUM_HEADS; ++h) {
      /* n 迭代间无依赖：各 key 单独求 acc，写 scaled_score[m][h][n]。 */
      for (int n = 0; n <= m; ++n) {
        uint32_t acc = 0;
        /* 迭代间有依赖：第 d 次的 acc -> 第 d+1 次加法。 */
        for (int d = 0; d < MHA_HEAD_DIM; ++d) {
          acc += q[m][h * MHA_HEAD_DIM + d] * k_cache[h][n][d];
        }
        scaled_score[m][h][n] = (int32_t)(acc >> MHA_SCALE_SHIFT);
      }
      /* 清零循环各 n 无迭代间依赖；屏蔽项不参与后面的最大值扫描。 */
      for (int n = m + 1; n < MHA_SEQ_LEN; ++n) {
        scaled_score[m][h][n] = 0;
      }

      /* 有效 score 循环完成 -> 最大值扫描；第 n 次的 max_score[m][h] -> 第 n+1 次比较。 */
      max_score[m][h] = scaled_score[m][h][0];
      for (int n = 1; n <= m; ++n) {
        if (scaled_score[m][h][n] > max_score[m][h]) {
          max_score[m][h] = scaled_score[m][h][n];
        }
      }
    }
  }

  /* 3. delta/比较占位/sum：一次 EQU 保留全部并列最大项，sum 至少为 1。
   * 最大值扫描完成 -> 本阶段；m/h 迭代间无依赖，各行分别求 sum。
   */
  for (int m = 0; m < MHA_SEQ_LEN; ++m) {
    for (int h = 0; h < MHA_NUM_HEADS; ++h) {
      sum[m][h] = 0;
      /* 迭代间有依赖：第 n 次的 sum[m][h] -> 第 n+1 次加法；只读最终 max_score。 */
      for (int n = 0; n <= m; ++n) {
        int32_t delta = scaled_score[m][h][n] - max_score[m][h];
        score_work[m][h][n] = (delta == 0);
        sum[m][h] += score_work[m][h][n];
      }
      /* 清零循环各 n 无迭代间依赖，也不参与前面的有效项求和。 */
      for (int n = m + 1; n < MHA_SEQ_LEN; ++n) {
        score_work[m][h][n] = 0;
      }
    }
  }

  /* 4. P 用 8 表示 1；sum<=8，故并列最大项的 P 也不会全部被截成 0。
   * 求和完成 -> 归一化；m/h/n 迭代间无依赖，各项只读所属行的最终 sum。
   */
  for (int m = 0; m < MHA_SEQ_LEN; ++m) {
    for (int h = 0; h < MHA_NUM_HEADS; ++h) {
      for (int n = 0; n <= m; ++n) {
        normalized_score[m][h][n] =
            (score_work[m][h][n] << MHA_PROB_SHIFT) / sum[m][h];
      }
      /* 无效 n 各自写零，不读取 score_work/sum。 */
      for (int n = m + 1; n < MHA_SEQ_LEN; ++n) {
        normalized_score[m][h][n] = 0;
      }
    }
  }

  /* 5. PV：只累加有效前缀，保留 P 的 8 倍尺度；恢复除法的位置见文件头。
   * 归一化及 V 投影完成 -> 本阶段；m/h/d 迭代间无依赖，各输出单独求 acc。
   */
  for (int m = 0; m < MHA_SEQ_LEN; ++m) {
    for (int h = 0; h < MHA_NUM_HEADS; ++h) {
      for (int d = 0; d < MHA_HEAD_DIM; ++d) {
        int32_t acc = 0;
        /* 迭代间有依赖：第 n 次的 acc -> 第 n+1 次加法。 */
        for (int n = 0; n <= m; ++n) {
          acc += normalized_score[m][h][n] * (int32_t)v_cache[h][n][d];
        }
        attn_out[m][h * MHA_HEAD_DIM + d] = acc;
      }
    }
  }

  /* 6. 输出投影：attn_out[8][32] × Wo[32][32] -> y[8][32]，继续保留 8 倍概率尺度。
   * PV 写完本行 attn_out -> 本阶段；m/j 迭代间无依赖，各输出单独求 acc。
   */
  for (int m = 0; m < MHA_SEQ_LEN; ++m) {
    for (int j = 0; j < MHA_D_MODEL; ++j) {
      int32_t acc = 0;
      /* 迭代间有依赖：第 i 次的 acc -> 第 i+1 次加法。 */
      for (int i = 0; i < MHA_D_MODEL; ++i) {
        acc += attn_out[m][i] * (int32_t)wo[i][j];
      }
      y[m][j] = acc;
    }
  }
}

#ifndef AIHOT_NO_MAIN
int main(void) {
  const int seq_len = 8, d_model = 32, num_heads = 2, kv_max = 32;
  const int head_dim = d_model / num_heads;
  const float score_scale = 0.25f;
  float x[seq_len * d_model], y[seq_len * d_model];
  float wq[d_model * d_model], wk[d_model * d_model];
  float wv[d_model * d_model], wo[d_model * d_model];
  float k_cache[num_heads * kv_max * head_dim], v_cache[num_heads * kv_max * head_dim];

  for (int i = 0; i < seq_len * d_model; ++i) {
    x[i] = (float)(i % 19 - 9) * 0.0625f;
  }
  for (int i = 0; i < d_model * d_model; ++i) {
    wq[i] = (float)(i % 7 - 3) * 0.03125f;
    wk[i] = (float)(i % 11 - 5) * 0.03125f;
    wv[i] = (float)(i % 13 - 6) * 0.03125f;
    wo[i] = (float)(i % 5 - 2) * 0.03125f;
  }
  for (int i = 0; i < num_heads * kv_max * head_dim; ++i) {
    k_cache[i] = v_cache[i] = 0.f;
  }

  mha_prefill_fp32(x, wq, wk, wv, wo, k_cache, v_cache, y,
      seq_len, d_model, num_heads, kv_max, score_scale);
  printf("mha_prefill_fp32: tokens=%d, d_model=%d, heads=%d, y[0]=%.9g\n",
      seq_len, d_model, num_heads, y[0]);
  return 0;
}
#endif
