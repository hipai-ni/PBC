#ifndef CW_INT_H
#define CW_INT_H
#include "coral_host.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Integer case-world reference helpers.
 * Products are the low 32 bits of a signed 64-bit multiply.
 * Q15: pi = 32768. Division truncates toward zero.
 */

#define CW_Q15      32768
#define CW_PI_Q15   32768
#define CW_2PI_Q15  65536
#define CW_HPI_Q15  16384

typedef struct HuffNode {
    int32_t sym;
    int32_t freq;
    int32_t left;
    int32_t right;
} HuffNode;

#define N_PKT           4
#define N_PKT_W         8
#define N_RULE          4
#define N_RULE_W        4
#define PKT_DST         0
#define PKT_SRC         1
#define PKT_PROTO       2
#define PKT_TTL         3
#define PKT_PAY         4
#define PKT_STATUS      5
#define PKT_PORT        6
#define PKT_HIT         7
#define PKT_ACT_DROP    0
#define PKT_ACT_REWRITE 1
#define PKT_ACT_SPORT   2
#define PKT_WC          ((int32_t)-1)

static inline int32_t cw_sat32(int64_t v)
{
    if (v > 2147483647LL) return 2147483647;
    if (v < -2147483647LL - 1) return (int32_t)(-2147483647 - 1);
    return (int32_t)v;
}

static inline int32_t cw_mullo(int32_t a, int32_t b)
{
    return (int32_t)((int64_t)a * (int64_t)b);
}

/* 32-bit wrap add. Matches hevy grp0/grp4; signed overflow is not used. */
static inline int32_t cw_add32(int32_t a, int32_t b)
{
    return (int32_t)((uint32_t)a + (uint32_t)b);
}

static inline int32_t cw_q15_mul(int32_t a, int32_t b)
{
    return (int32_t)(((int64_t)a * (int64_t)b) >> 15);
}

static inline int32_t cw_isqrt_u32(uint32_t n)
{
    uint32_t op = n;
    uint32_t res = 0;
    uint32_t one = 1u << 30;

    while (one > op)
        one >>= 2;
    while (one != 0u) {
        if (op >= res + one) {
            op -= res + one;
            res = (res >> 1) + one;
        } else {
            res >>= 1;
        }
        one >>= 2;
    }
    return (int32_t)res;
}

static inline int32_t cw_isqrt_u64(uint64_t n)
{
    uint64_t op = n;
    uint64_t res = 0;
    uint64_t one = 1ULL << 62;

    while (one > op)
        one >>= 2;
    while (one != 0ULL) {
        if (op >= res + one) {
            op -= res + one;
            res = (res >> 1) + one;
        } else {
            res >>= 1;
        }
        one >>= 2;
    }
    if (res > 2147483647ULL)
        return 2147483647;
    return (int32_t)res;
}

#endif
