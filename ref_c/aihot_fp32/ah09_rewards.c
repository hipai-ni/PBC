/* rewards — GRPO 组内 (x-mean)/std。算法同 benchmark aihot/cpu/rewards.c。 */
#include <math.h>
#include <stdio.h>

void rewards_fp32(const float* scores, float* rewards, int g, float eps) {
  int i;
  float mean = 0.f, var = 0.f, inv_std;
  /* 迭代间有依赖：第 i 次的 mean -> 第 i+1 次加法。 */
  for (i = 0; i < g; ++i) {
    mean += scores[i];
  }
  /* 求和循环完成 -> mean -> 方差循环。 */
  mean /= (float)g;
  /* 迭代间有依赖：第 i 次的 var -> 第 i+1 次加法；各次只读最终 mean。 */
  for (i = 0; i < g; ++i) {
    float d = scores[i] - mean;
    var += d * d;
  }
  /* 方差循环完成 -> inv_std -> 输出循环。 */
  inv_std = 1.f / sqrtf(var / (float)g + eps);
  /* 迭代间无依赖（rewards 不覆盖后续输入）：只读 mean/inv_std，写各自的 rewards[i]。 */
  for (i = 0; i < g; ++i) {
    rewards[i] = (scores[i] - mean) * inv_std;
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int group_size = 64;
  const float eps = 1e-8f;
  float scores[group_size], rewards[group_size];
  for (int i = 0; i < group_size; ++i) {
    scores[i] = (float)(i % 17 - 8) * 0.125f;
  }
  rewards_fp32(scores, rewards, group_size, eps);
  printf("rewards_fp32: group_size=%d, rewards[0]=%.9g\n", group_size, rewards[0]);
  return 0;
}
#endif
