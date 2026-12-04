#include "coral_host.h"
#include "coral_vec.h"

static void pool_vec(const float *in, float *out, int n, int c, int h, int w,
                     int kh, int kw, int sh, int sw) {
  int ni, ci, oh, ow, i, j;
  int H = (h - kh) / sh + 1;
  int W = (w - kw) / sw + 1;
  float win[16];
  for (ni = 0; ni < n; ni++) {
    for (ci = 0; ci < c; ci++) {
      for (oh = 0; oh < H; oh++) {
        for (ow = 0; ow < W; ow++) {
          int t = 0;
          for (i = 0; i < kh; i++)
            for (j = 0; j < kw; j++)
              win[t++] = in[(((ni * c + ci) * h + oh * sh + i) * w + ow * sw + j)];
          out[(((ni * c + ci) * H + oh) * W + ow)] = vec_max_f32(win, t);
        }
      }
    }
  }
}

int main(void) {
  enum { H = 8, W = 8, KH = 2, KW = 2, SH = 2, SW = 2 };
  enum { OH = (H - KH) / SH + 1, OW = (W - KW) / SW + 1 };
  float x[H * W], y[OH * OW], ref[OH * OW];
  int i, oh, ow, a, b, fail;
  uint64_t t0, t1;
  for (i = 0; i < H * W; i++)
    x[i] = (float)(i % 17 - 8) * 0.125f;
  for (oh = 0; oh < OH; oh++) {
    for (ow = 0; ow < OW; ow++) {
      float mv = x[(oh * SH) * W + ow * SW];
      for (a = 0; a < KH; a++)
        for (b = 0; b < KW; b++) {
          float v = x[(oh * SH + a) * W + ow * SW + b];
          if (v > mv)
            mv = v;
        }
      ref[oh * OW + ow] = mv;
    }
  }
  t0 = rd_cycles();
  pool_vec(x, y, 1, 1, H, W, KH, KW, SH, SW);
  t1 = rd_cycles();
  fail = check_f("ah17_maxpool2d", y, ref, OH * OW);
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  printf(fail ? "FAIL ah17_maxpool2d\n" : "PASS ah17_maxpool2d\n");
  return fail;
}
