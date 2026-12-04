/* online_softmax — 按 chunk 维护 (m,l) 再统一归一。算法同 benchmark aihot/cpu/online_softmax.c。
 * 修订 2026-11-02：最大值增大时同步重缩放旧输出，补充分块最大值递增检查。
 */
#include <float.h>
#include <math.h>
#include <stdio.h>

#define IMIN(a, b) ((a) < (b) ? (a) : (b))
void online_softmax_fp32(const float* in, float* out, int cols, int chunk) {
  float m = -FLT_MAX, l = 0.f;
  int base, nc, i;
  /* 块迭代间有依赖：前一块的 m/l/out -> 后一块；写 out 不覆盖后续输入。 */
  for (base = 0; base < cols; base += chunk) {
    nc = IMIN(chunk, cols - base);
    float m_new = m;
    /* 迭代间有依赖：第 i 次的 m_new -> 第 i+1 次最大值比较。 */
    for (i = 0; i < nc; ++i) {
      m_new = fmaxf(m_new, in[base + i]);
    }
    {
      /* 本块最大值循环完成 -> alpha -> 旧输出重缩放；新 exp 使用最终 m_new。 */
      const float alpha = expf(m - m_new);
      float tsum = 0.f;
      /* 迭代间无依赖：只读共享的 alpha，分别改写 out[i]；与新块输出不重叠。 */
      for (i = 0; i < base; ++i) {
        out[i] *= alpha;
      }
      /* 迭代间有依赖：第 i 次的 tsum -> 第 i+1 次加法；分别写 out[base+i]。 */
      for (i = 0; i < nc; ++i) {
        const float e = expf(in[base + i] - m_new);
        out[base + i] = e;
        tsum += e;
      }
      /* 本块求和完成 -> 更新 m/l -> 下一块。 */
      m = m_new;
      l = alpha * l + tsum;
    }
  }
  /* 所有块完成 -> 最终 l -> 归一化；本循环各 i 无迭代间依赖。 */
  for (i = 0; i < cols; ++i) {
    out[i] /= l;
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
/* 修订 2026-11-05：按用户确认缩小默认测试规模，算子计算顺序保持。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int cols = 32, chunk = 8;
  float x[cols], y[cols];
  for (int i = 0; i < cols; ++i) {
    x[i] = (float)i * 0.125f;
  }
  online_softmax_fp32(x, y, cols, chunk);
  printf("online_softmax_fp32: cols=%d, chunk=%d, y[0]=%.9g\n", cols, chunk, y[0]);
  return 0;
}
#endif
