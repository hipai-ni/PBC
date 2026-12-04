/* ============================================================================
 * File: cw34_packet_proc.c
 * Description:
 *     Match-Action Table (MAT) packet processor in int32.
 *     Each packet has 8 words: dst, src, proto, ttl, payload, status, out_port, hit_rule.
 *     Each rule has 4 words: dst, proto, action, arg (-1 = wildcard; first hit wins).
 *     Actions: 0 = drop, 1 = rewrite dst=arg (ttl--, port=0), 2 = set port=arg (ttl--).
 *     Returns number of forwarded packets.
 * Revision:
 *     r0p0: Integer MAT reference. 2026/10/06
 *     r0p1: Standalone clean C without private headers. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

#define N_PKT_W         8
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

int32_t packet_proc(int32_t *buf, int32_t n_pkt, const int32_t *rules, int32_t n_rule)
{
    int32_t p, r;
    int32_t n_fwd = 0;

    if (!buf || n_pkt <= 0) {
        return 0;
    }
    if (!rules || n_rule < 0) {
        n_rule = 0;
    }

    for (p = 0; p < n_pkt; ++p) {
        int32_t *pkt = buf + p * N_PKT_W;
        int32_t dst = pkt[PKT_DST];
        int32_t proto = pkt[PKT_PROTO];
        int32_t ttl = pkt[PKT_TTL];
        int32_t hit = -1;
        int32_t act = PKT_ACT_DROP;
        int32_t arg = 0;

        if (ttl > 0) {
            for (r = 0; r < n_rule; ++r) {
                const int32_t *rule = rules + r * N_RULE_W;
                int32_t rd = rule[0], rp = rule[1];
                if ((rd == PKT_WC || rd == dst) && (rp == PKT_WC || rp == proto)) {
                    hit = r;
                    act = rule[2];
                    arg = rule[3];
                    break;
                }
            }
        }

        pkt[PKT_HIT] = hit;
        if (hit < 0 || act == PKT_ACT_DROP || ttl <= 0) {
            pkt[PKT_STATUS] = 1;
            pkt[PKT_PORT] = -1;
            continue;
        }
        if (act == PKT_ACT_REWRITE) {
            pkt[PKT_DST] = arg;
            pkt[PKT_PORT] = 0;
        } else if (act == PKT_ACT_SPORT) {
            pkt[PKT_PORT] = arg;
        } else {
            pkt[PKT_STATUS] = 1;
            pkt[PKT_PORT] = -1;
            continue;
        }
        pkt[PKT_TTL] = ttl - 1;
        pkt[PKT_STATUS] = 0;
        n_fwd++;
    }
    return n_fwd;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <stdio.h>
#include <string.h>

int main(void)
{
    const int32_t rules[12] = {
        10, 6, PKT_ACT_REWRITE, 20,
        11, 17, PKT_ACT_DROP, 0,
        PKT_WC, 1, PKT_ACT_SPORT, 7
    };
    int32_t buf[40];
    const int32_t gold[40] = {
        20, 1,  6, 7, 100, 0,  0,  0, /* exact rewrite */
        11, 2, 17, 4, 200, 1, -1,  1, /* rule drop */
        12, 3,  1, 0, 300, 1, -1, -1, /* ttl == 0 drop */
        99, 4,  6, 5, 400, 1, -1, -1, /* miss drop */
        55, 5,  1, 3, 500, 0,  7,  2  /* wildcard sport */
    };
    int32_t n_fwd;
    int fail = 0;

    memset(buf, 0, sizeof(buf));
    buf[0]  = 10; buf[1]  = 1; buf[2]  = 6;  buf[3]  = 8; buf[4]  = 100;
    buf[8]  = 11; buf[9]  = 2; buf[10] = 17; buf[11] = 4; buf[12] = 200;
    buf[16] = 12; buf[17] = 3; buf[18] = 1;  buf[19] = 0; buf[20] = 300;
    buf[24] = 99; buf[25] = 4; buf[26] = 6;  buf[27] = 5; buf[28] = 400;
    buf[32] = 55; buf[33] = 5; buf[34] = 1;  buf[35] = 4; buf[36] = 500;

    n_fwd = packet_proc(buf, 5, rules, 3);
    if (!(n_fwd == 2 && memcmp(buf, gold, sizeof(gold)) == 0)) {
        fail = 1;
    }

    printf("packet_proc(int32, 5 pkts x 3 rules): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
