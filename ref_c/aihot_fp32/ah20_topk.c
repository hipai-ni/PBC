/* topk — 每行最大的k项；相等时保留先出现的下标。合法参数：0<k<=cols。
 * 修订 2026-11-02：候选有效性与数值分开，修复-FLT_MAX输入丢失下标；k改为参数。
 */
#include <stdio.h>

static void insert_topk(float v, int idx, float *vals, int *idxs, int k) {
  if (idxs[k - 1] >= 0 && v <= vals[k - 1]) {
    return;
  }
  int p = k - 1;
  /* 迭代间有顺序依赖：本次读 vals/idxs 的 p-1 槽 -> 下次写该槽；p-- -> 下次判断。 */
  while (p > 0 && (idxs[p - 1] < 0 || v > vals[p - 1])) {
    vals[p] = vals[p - 1];
    idxs[p] = idxs[p - 1];
    --p;
  }
  /* 移位循环结束 -> 在最终位置 p 插入候选。 */
  vals[p] = v;
  idxs[p] = idx;
}

void topk_fp32(const float *in, float *out_val, int *out_idx, int rows, int cols, int k) {
  /* r 迭代间无依赖（输入、输出不重叠）：每行使用各自的 vals/idxs。 */
  for (int r = 0; r < rows; ++r) {
    float vals[k];
    int idxs[k];
    /* 迭代间无依赖：各 i 初始化不同的候选槽。 */
    for (int i = 0; i < k; ++i) {
      vals[i] = 0.f;
      idxs[i] = -1;
    }
    /* 初始化完成 -> 候选扫描；第 c 次更新的 vals/idxs -> 第 c+1 次插入。 */
    for (int c = 0; c < cols; ++c) {
      insert_topk(in[(size_t)r * cols + c], c, vals, idxs, k);
    }
    /* 候选扫描完成 -> 输出；i 迭代间无依赖，分别读取 vals[i]/idxs[i]。 */
    for (int i = 0; i < k; ++i) {
      out_val[(size_t)r * k + i] = vals[i];
      out_idx[(size_t)r * k + i] = idxs[i];
    }
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
/* 修订 2026-11-05：按用户确认缩小默认测试规模，算子计算顺序保持。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int rows = 16, cols = 16, k = 8;
  float x[rows * cols], values[rows * k];
  int indices[rows * k];
  for (int i = 0; i < rows * cols; ++i) {
    x[i] = (float)(i % 17 - 8) * 0.125f;
  }
  topk_fp32(x, values, indices, rows, cols, k);
  printf("topk_fp32: rows=%d, cols=%d, k=%d, first_idx=%d\n", rows, cols, k, indices[0]);
  return 0;
}
#endif
