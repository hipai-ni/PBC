// ============================================================================
// File: l1_compute.c
// Description:
//     l1_compute_upc golden (same kernel as 2_compute): for i in [0, in_len),
//         Y[i] = swap16(A[addr_start + i])
//     HW deploys 4x UPT replicas; this C ref is one stream's bitmatch model.
//     Matches app/l1/2_compute_upc/l1_compute.v ref_prmt_swap16.
// Revision:
//     r0p0: initial C golden and selftest. 2026/10/20
// ToDo:
//     Multi-UPT host harness left to UPC bring-up; single-stream selftest here.
// ============================================================================

// ============================================================================
// 1. Setup Env
// ============================================================================

#include <stdio.h>
#include <stdint.h>
#include <string.h>

#include "perf_monitor.h"

typedef uint32_t dtype;

#define IN_LEN       16
#define ADDR_START   16

#ifndef DATA_DISTRIBUTION
#define DATA_DISTRIBUTION 0
#endif
#if (DATA_DISTRIBUTION != 0) && (DATA_DISTRIBUTION != 1)
#error DATA_DISTRIBUTION must be 0 (linear) or 1 (random)
#endif

// ============================================================================
// 2. Design
// ============================================================================

dtype l1_compute_swap16(dtype x)
{
	return ((x & 0xffffu) << 16) | ((x >> 16) & 0xffffu);
}

int l1_compute(const dtype *A, dtype *Y, int in_len, int addr_start)
{
	int i;

	if (in_len <= 0)
		return 0;

	for (i = 0; i < in_len; i++)
		Y[i] = l1_compute_swap16(A[addr_start + i]);
	return in_len;
}

// ============================================================================
// 3. Test
// ============================================================================

static uint32_t g_seed = 1u;

static uint32_t next_rand(void)
{
	g_seed = g_seed * 1103515245u + 12345u;
	return g_seed;
}

static void fill_mb0(dtype *a, int n)
{
	int i;

	for (i = 0; i < n; i++) {
		if (DATA_DISTRIBUTION == 0)
			a[i] = (dtype)((0u << 16) + 0x12345678u + (uint32_t)i);
		else
			a[i] = (dtype)next_rand();
	}
}

static int check_vec(const char *name, const dtype *got, const dtype *exp, int n)
{
	int i;
	int errors = 0;

	printf("%s[%d]:", name, n);
	for (i = 0; i < n; i++)
		printf(" %08x", (unsigned)got[i]);
	printf("\n");

	for (i = 0; i < n; i++) {
		if (got[i] != exp[i]) {
			printf("FAIL: %s[%d]=%08x expected %08x\n",
			       name, i, (unsigned)got[i], (unsigned)exp[i]);
			errors++;
		}
	}
	return errors;
}

int test_l1_compute_upc(void)
{
	dtype mb0[1024];
	dtype out[IN_LEN];
	dtype exp[IN_LEN];
	int i;
	int n;
	int errors = 0;
	uint64_t cycle0, cycle1;

	printf("test_l1_compute_upc: DATA_DISTRIBUTION=%d (%s)\n",
	       DATA_DISTRIBUTION,
	       DATA_DISTRIBUTION == 0 ? "linear" : "random");

	g_seed = 1u;
	memset(mb0, 0, sizeof(mb0));
	fill_mb0(mb0, ADDR_START + IN_LEN);

	for (i = 0; i < IN_LEN; i++)
		exp[i] = l1_compute_swap16(mb0[ADDR_START + i]);

	memset(out, 0, sizeof(out));

	cycle0 = perf_monitor_start();
	n = l1_compute(mb0, out, IN_LEN, ADDR_START);
	cycle1 = perf_monitor_end();
	if (n != IN_LEN) {
		printf("FAIL: l1_compute returned %d expected %d\n", n, IN_LEN);
		errors++;
	}

	errors += check_vec("out", out, exp, IN_LEN);

	printf("cycle dut: %llu\n", (unsigned long long)(cycle1 - cycle0));
	if (errors == 0)
		printf("test_l1_compute_upc: PASS\n");
	else
		printf("test_l1_compute_upc: FAIL (%d errors)\n", errors);

	return errors;
}

// ============================================================================
// 4. Run
// ============================================================================

int main(void)
{
	return test_l1_compute_upc() == 0 ? 0 : 1;
}

// ============================================================================
// EoF
// ============================================================================
