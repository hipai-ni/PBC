#include "gemmini_bench.h"

extern int32_t packet_proc(int32_t *buf, int32_t n_pkt, const int32_t *rules, int32_t n_rule);

int main(void)
{
    enum { PACKETS = 5, RULES = 3, PACKET_WORDS = 8, RULE_WORDS = 4, GUARD = 0x5aa55aa5 };
    static const int32_t rules[RULES * RULE_WORDS] = {10, 6, 1, 20, 11, 17, 0, 0, -1, 1, 2, 7};
    int32_t packets[PACKETS * PACKET_WORDS] = {
        10, 1,  6, 8, 100, GUARD, GUARD, GUARD,
        11, 2, 17, 4, 200, GUARD, GUARD, GUARD,
        12, 3,  1, 0, 300, GUARD, GUARD, GUARD,
        99, 4,  6, 5, 400, GUARD, GUARD, GUARD,
        55, 5,  1, 4, 500, GUARD, GUARD, GUARD,
    };
    static const int32_t expected[PACKETS * PACKET_WORDS] = {
        20, 1,  6, 7, 100, 0,  0,  0,
        11, 2, 17, 4, 200, 1, -1,  1,
        12, 3,  1, 0, 300, 1, -1, -1,
        99, 4,  6, 5, 400, 1, -1, -1,
        55, 5,  1, 3, 500, 0,  7,  2,
    };

    uint64_t cycle_start = gemmini_rdcycle();
    uint64_t inst_start = gemmini_rdinstret();
    int32_t forwarded = packet_proc(packets, PACKETS, rules, RULES);
    uint64_t instret = gemmini_rdinstret() - inst_start;
    uint64_t cycles = gemmini_rdcycle() - cycle_start;
    int mismatch = forwarded != 2;
    for (int i = 0; i < PACKETS * PACKET_WORDS; ++i)
        mismatch += packets[i] != expected[i];

    return gemmini_emit_report("cw34_packet_proc", "rocket_scalar", "5 packets, 3 match-action rules",
                               "packet", PACKETS, cycles, instret, cycles, instret, mismatch, 0, 0,
                               "direct packet_proc call; exact packet fields and forwarded count");
}
