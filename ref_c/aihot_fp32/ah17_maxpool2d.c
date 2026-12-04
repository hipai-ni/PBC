/* maxpool2d_fp32 — NCHW，kernel 与 stride 由参数给，无 padding。滑窗比较。 */
#include <stdio.h>

void maxpool2d_fp32(const float* in, float* out, int n, int c, int h, int w,
    int kh, int kw, int sh, int sw) {
  int ni, ci, oh, ow, i, j;
  int H = (h - kh) / sh + 1;
  int W = (w - kw) / sw + 1;
  /* ni/ci/oh/ow 迭代间无依赖（in/out 不重叠）：各窗口单独求 mv，写不同输出。 */
  for (ni = 0; ni < n; ++ni) {
    for (ci = 0; ci < c; ++ci) {
      for (oh = 0; oh < H; ++oh) {
        for (ow = 0; ow < W; ++ow) {
          float mv = in[(((ni * c + ci) * h + oh * sh) * w + ow * sw)];
          /* 窗口内 i/j 迭代间有依赖：上次更新的 mv -> 下次比较。 */
          for (i = 0; i < kh; ++i) {
            for (j = 0; j < kw; ++j) {
              float v = in[(((ni * c + ci) * h + oh * sh + i) * w + ow * sw + j)];
              if (v > mv) {
                mv = v;
              }
            }
          }
          /* 窗口扫描完成 -> 写该窗口的输出。 */
          out[(((ni * c + ci) * H + oh) * W + ow)] = mv;
        }
      }
    }
  }
}

/* 修订 2026-11-02：统一FP32入口；main只准备数据并调用，独立验证不混入算子。 */
/* 修订 2026-11-05：按用户确认缩小默认测试规模，算子计算顺序保持。 */
#ifndef AIHOT_NO_MAIN
int main(void) {
  const int batch = 1, channels = 1, h = 8, w = 8;
  const int kh = 2, kw = 2, sh = 2, sw = 2;
  const int oh = (h - kh) / sh + 1, ow = (w - kw) / sw + 1;
  float x[batch * channels * h * w], y[batch * channels * oh * ow];
  for (int i = 0; i < batch * channels * h * w; ++i) {
    x[i] = (float)(i % 17 - 8) * 0.125f;
  }
  maxpool2d_fp32(x, y, batch, channels, h, w, kh, kw, sh, sw);
  printf("maxpool2d_fp32: h=%d, w=%d, y[0]=%.9g\n", h, w, y[0]);
  return 0;
}
#endif
