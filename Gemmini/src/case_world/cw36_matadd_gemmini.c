#include "gemmini_bench.h"

extern void matadd(const int32_t *a, const int32_t *b, int32_t *c, int32_t n);

int main(void)
{
    enum { N = 64 };
    int32_t a[N] = {INT32_MAX, INT32_MIN, -7};
    int32_t b[N] = {1, -1, 7};
    int32_t output[N] = {0};
    for (int i = 3; i < N; ++i) {
        a[i] = (4217 * i) % 221 - 164;
        b[i] = (43 * i) % 151 - 49;
    }

    uint64_t cycle_start = gemmini_rdcycle();
    uint64_t inst_start = gemmini_rdinstret();
    matadd(a, b, output, N);
    uint64_t instret = gemmini_rdinstret() - inst_start;
    uint64_t cycles = gemmini_rdcycle() - cycle_start;
    int mismatch = (output[0] != INT32_MIN) + (output[1] != INT32_MAX) + (output[2] != 0);
    /* Independent sums for the first (64-element) default CaseWorld frame. */
    static const int32_t expected_tail[N - 3] = {
        -30, -120, -59, 2, 63, -27, 34, 95, 5, 66, -94, -33,
        -123, -62, -1, -91, -30, 31, 92, 2, 63, 124, -187, -126,
        -65, -4, -94, -33, 28, -62, -1, 60, 121, 31, -129, -68,
        -158, -97, -36, 25, -65, -4, 57, -33, 28, 89, 150, -161,
        -100, -39, -129, -68, -7, 54, -36, 25, 86, -4, 57, -103,
        -42,
    };
    for (int i = 3; i < N; ++i)
        mismatch += output[i] != expected_tail[i - 3];

    return gemmini_emit_report("cw36_matadd", "rocket_scalar", "64 flattened int32 elements",
                               "element", N, cycles, instret, cycles, instret, mismatch, 0, 0,
                               "direct matadd call; exact modulo-2^32 sum including both wraparound directions");
}
