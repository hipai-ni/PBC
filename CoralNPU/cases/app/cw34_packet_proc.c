#include "cw_int.h"

/* MAT packet processor. Buffer of n_pkt packets, each N_PKT_W words:
 * dst, src, proto, ttl, payload, status, out_port, hit_rule.
 * Rules: dst, proto, action, arg. dest/proto == PKT_WC is wildcard.
 * First hit wins. ttl<=0 skips match and drops.
 * action 0 drop; 1 rewrite dst=arg, ttl--, port 0; 2 set port=arg, ttl--.
 * Returns the number of forwarded packets.
 */
int32_t packet_proc(int32_t *buf, int32_t n_pkt, const int32_t *rules, int32_t n_rule)
{
    int32_t p, r, n_fwd = 0;

    if (!buf || n_pkt < 0)
        return 0;
    if (!rules)
        n_rule = 0;

    for (p = 0; p < n_pkt; p++) {
        int32_t *pkt = buf + p * N_PKT_W;
        int32_t dst = pkt[PKT_DST];
        int32_t proto = pkt[PKT_PROTO];
        int32_t ttl = pkt[PKT_TTL];
        int32_t hit = -1;
        int32_t act = PKT_ACT_DROP;
        int32_t arg = 0;

        if (ttl > 0) {
            for (r = 0; r < n_rule; r++) {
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
        if (act == PKT_ACT_REWRITE)
            pkt[PKT_DST] = arg;
        else if (act == PKT_ACT_SPORT)
            pkt[PKT_PORT] = arg;
        else {
            pkt[PKT_STATUS] = 1;
            pkt[PKT_PORT] = -1;
            continue;
        }
        pkt[PKT_TTL] = ttl - 1;
        pkt[PKT_STATUS] = 0;
        if (act != PKT_ACT_SPORT)
            pkt[PKT_PORT] = 0;
        n_fwd++;
    }
    return n_fwd;
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int32_t rules[12] = {
        10, 6, PKT_ACT_REWRITE, 20,
        11, 17, PKT_ACT_DROP, 0,
        PKT_WC, 1, PKT_ACT_SPORT, 7
    };
    int32_t buf[32];
    int32_t gold[32] = {
        20, 1, 6, 7, 100, 0, 0, 0,
        11, 2, 17, 4, 200, 1, -1, 1,
        12, 3, 1, 0, 300, 1, -1, -1,
        99, 4, 6, 5, 400, 1, -1, -1
    };
    int32_t n_fwd;
    uint64_t t0, t1;
    int fail = 0;

    memset(buf, 0, sizeof(buf));
    buf[0] = 10; buf[1] = 1; buf[2] = 6; buf[3] = 8; buf[4] = 100;
    buf[8] = 11; buf[9] = 2; buf[10] = 17; buf[11] = 4; buf[12] = 200;
    buf[16] = 12; buf[17] = 3; buf[18] = 1; buf[19] = 0; buf[20] = 300;
    buf[24] = 99; buf[25] = 4; buf[26] = 6; buf[27] = 5; buf[28] = 400;

    t0 = perf_monitor_start();
    n_fwd = packet_proc(buf, 4, rules, 3);
    t1 = perf_monitor_end();
    if (!(n_fwd == 1 && memcmp(buf, gold, sizeof(gold)) == 0))
        fail = 1;
    printf("LAT packet_proc cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "packet_proc: FAIL\n" : "packet_proc: PASS\n");
    return fail;
}
