// ============================================================================
// File: l1_branch1_0.c
// Description:
//     branch + saturate after scalar ADD (fork of l1_branch1: *c -> +c)
//     for (i = 0; i < len; i++) {
//         uint32_t v = A[i] + c;
//         if (v > t) v = SAT;
//         A[i] = v;
//     }
// Revision:
//     r0p0: mul->add fork from 3_branch1. Agent, 2026/10/11
//     r0p1: DUT timed with perf_monitor_start/end. Agent, 2026/10/11
// ============================================================================

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "perf_monitor.h"

#ifndef DATA_DISTRIBUTION
#define DATA_DISTRIBUTION 0 /* 0=linear, 1=random */
#endif

#if (DATA_DISTRIBUTION != 0) && (DATA_DISTRIBUTION != 1)
#error "DATA_DISTRIBUTION must be 0 (linear) or 1 (random)"
#endif

#define IN_LEN          32
#define ADDR_START      0x10
#define INPUT_BASE      250u
#define SCALAR_C        2u
#define SCALAR_T        0x102u   /* sat when A+c > t  <=>  A > 0x100 */
#define SCALAR_SAT      0x5555FFFFu

static uint32_t mb0[1024];
static uint32_t ref_out[IN_LEN];

static uint32_t ref_branch(uint32_t din)
{
	uint32_t v = din + SCALAR_C;
	if (v > SCALAR_T)
		v = SCALAR_SAT;
	return v;
}

static void fill_input(void)
{
	unsigned i;
#if DATA_DISTRIBUTION == 0
	for (i = 0; i < 1024; i++)
		mb0[i] = 0;
	for (i = 0; i < (unsigned)IN_LEN; i++)
		mb0[ADDR_START + i] = INPUT_BASE + i;
#else
	uint32_t seed = 0xC0FFEEu;
	for (i = 0; i < 1024; i++) {
		seed = seed * 1664525u + 1013904223u;
		mb0[i] = seed;
	}
#endif
}

static void l1_branch1_0(uint32_t *A, int len, uint32_t c, uint32_t t, uint32_t sat)
{
	int i;
	for (i = 0; i < len; i++) {
		uint32_t v = A[i] + c;
		if (v > t)
			v = sat;
		A[i] = v;
	}
}

static int test_l1_branch1_0(void)
{
	int i;
	int errors = 0;
	uint32_t work[IN_LEN];
	uint64_t cycle0, cycle1;

	fill_input();
	for (i = 0; i < IN_LEN; i++) {
		work[i] = mb0[ADDR_START + i];
		ref_out[i] = ref_branch(work[i]);
	}

	/* 2. test dut — timer tight around DUT only */
	cycle0 = perf_monitor_start();
	l1_branch1_0(work, IN_LEN, SCALAR_C, SCALAR_T, SCALAR_SAT);
	cycle1 = perf_monitor_end();

	/* 3. check result */
	for (i = 0; i < IN_LEN; i++) {
		if (work[i] != ref_out[i]) {
			printf("FAIL idx=%d got=0x%08x exp=0x%08x\n",
			       i, work[i], ref_out[i]);
			errors++;
		}
	}
	printf("cycle dut: %llu\n", (unsigned long long)(cycle1 - cycle0));
	if (errors == 0)
		printf("test_l1_branch1_0: PASS (%d)\n", IN_LEN);
	else
		printf("test_l1_branch1_0: FAIL %d/%d\n", IN_LEN - errors, IN_LEN);
	return errors == 0 ? 0 : 1;
}

int main(void)
{
	return test_l1_branch1_0();
}
