#include "cw_cordic.h"

/* Jacobi eigensolver for a real symmetric matrix, integer Q15 rotations.
 * Off-diagonal threshold 1e-6 becomes 0. atan/sin/cos are CORDIC Q15 (pi=32768).
 * phi = atan2(2*apq, app-aqq) / 2. Rotation products are Q15 multiplies.
 * B and the two column buffers are heap memory of length n*n and n.
 */
void dgeev(int32_t n, int32_t *A, int32_t *eigval, int32_t *V)
{
    int32_t i, j, p, q, iter;
    int32_t max_iter = 50;
    int32_t *B = (int32_t *)malloc((size_t)n * (size_t)n * sizeof(int32_t));

    memcpy(B, A, (size_t)n * (size_t)n * sizeof(int32_t));
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            V[i * n + j] = (i == j) ? CW_Q15 : 0;

    for (iter = 0; iter < max_iter; iter++) {
        int32_t max_off = 0;
        p = 0;
        q = 1;
        for (i = 0; i < n; i++) {
            for (j = i + 1; j < n; j++) {
                int32_t a = B[i * n + j];
                if (a < 0) a = -a;
                if (a > max_off) {
                    max_off = a;
                    p = i;
                    q = j;
                }
            }
        }
        if (max_off == 0)
            break;
        {
            int32_t app = B[p * n + p];
            int32_t aqq = B[q * n + q];
            int32_t apq = B[p * n + q];
            int32_t phi = cw_cordic_atan2(cw_sat32((int64_t)apq * 2),
                                          cw_sat32((int64_t)app - aqq)) / 2;
            int32_t c, s;
            int32_t *Bp = (int32_t *)malloc((size_t)n * sizeof(int32_t));
            int32_t *Bq = (int32_t *)malloc((size_t)n * sizeof(int32_t));

            cw_cordic_cossin(phi, &c, &s);
            for (i = 0; i < n; i++) {
                Bp[i] = cw_sat32((int64_t)cw_q15_mul(c, B[i * n + p]) + cw_q15_mul(s, B[i * n + q]));
                Bq[i] = cw_sat32((int64_t)cw_q15_mul(-s, B[i * n + p]) + cw_q15_mul(c, B[i * n + q]));
            }
            for (i = 0; i < n; i++) {
                B[i * n + p] = Bp[i];
                B[i * n + q] = Bq[i];
            }
            for (j = 0; j < n; j++) {
                Bp[j] = cw_sat32((int64_t)cw_q15_mul(c, B[p * n + j]) + cw_q15_mul(s, B[q * n + j]));
                Bq[j] = cw_sat32((int64_t)cw_q15_mul(-s, B[p * n + j]) + cw_q15_mul(c, B[q * n + j]));
            }
            for (j = 0; j < n; j++) {
                B[p * n + j] = Bp[j];
                B[q * n + j] = Bq[j];
            }
            B[p * n + q] = 0;
            B[q * n + p] = 0;
            for (i = 0; i < n; i++) {
                int32_t vip = V[i * n + p];
                int32_t viq = V[i * n + q];
                V[i * n + p] = cw_sat32((int64_t)cw_q15_mul(c, vip) + cw_q15_mul(s, viq));
                V[i * n + q] = cw_sat32((int64_t)cw_q15_mul(-s, vip) + cw_q15_mul(c, viq));
            }
            free(Bp);
            free(Bq);
        }
    }
    for (i = 0; i < n; i++)
        eigval[i] = B[i * n + i];
    free(B);
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t A[4] = {5, 0, 0, 7};
    int32_t eig[2], V[4];
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    dgeev(2, A, eig, V);
    t1 = perf_monitor_end();
    if (!(eig[0] == 5 && eig[1] == 7 && V[0] == 32768 && V[3] == 32768
          && V[1] == 0 && V[2] == 0))
        fail = 1;
    printf("LAT dgeev cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "dgeev: FAIL\n" : "dgeev: PASS\n");
    return fail;
}
