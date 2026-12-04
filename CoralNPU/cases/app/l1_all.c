// ============================================================================
// File: l1_all.c
// Description:
//     Cascade golden for l1_all (UCTL multi-start K1..K8).
//     Active portable bodies (match l1_all.v write_ref_out):
//       K1 simple : Y[i] = A[i] + scalar          (len=16, two channels)
//       K2 compute: Y[i] = swap16(A[addr_start+i]) (len=16)
//       K7 dep    : inductive x,y -> tmp=x+y       (len=32)
//     K3-K6/K8 are HW stubs (no ref stream).
//     Linear UDM: w = (bank<<28) + 0x01230000 + idx  (INIT_DATA_LINEAR=1).
// Revision:
//     r0p0: initial C golden and selftest. 2026/10/20
// ToDo:
// ============================================================================

// ============================================================================
// 1. Setup Env
// ============================================================================

#include <stdio.h>
#include <stdint.h>
#include <string.h>

#ifdef L1_REFERENCE_ONLY
#include <inttypes.h>
#else
#include "perf_monitor.h"
#endif

typedef uint32_t dtype;

#define IN_LEN_K1       16
#define IN_LEN_K2       16
#define IN_LEN_K7       32
#define ADDR_START_K2   16
#define SCALAR          0x12340000u
#define INIT0           1u
#define INIT1           1u

#define REF0_LEN  (IN_LEN_K1 + IN_LEN_K2 + IN_LEN_K7) /* 64 */
#define REF1_LEN  IN_LEN_K1

#ifndef DATA_DISTRIBUTION
#define DATA_DISTRIBUTION 0 /* 0=linear bank<<28, 1=random */
#endif
#if (DATA_DISTRIBUTION != 0) && (DATA_DISTRIBUTION != 1)
#error DATA_DISTRIBUTION must be 0 (linear) or 1 (random)
#endif

// ============================================================================
// 2. Design
// ============================================================================

static dtype swap16(dtype x)
{
	return ((x & 0xffffu) << 16) | ((x >> 16) & 0xffffu);
}

/* K1: simple add */
static int k1_simple(const dtype *A, dtype *Y, int n, dtype s)
{
	int i;
	if (n <= 0)
		return 0;
	for (i = 0; i < n; i++)
		Y[i] = (dtype)((uint32_t)A[i] + (uint32_t)s);
	return n;
}

/* K2: halfword swap */
static int k2_compute(const dtype *A, dtype *Y, int n, int addr_start)
{
	int i;
	if (n <= 0)
		return 0;
	for (i = 0; i < n; i++)
		Y[i] = swap16(A[addr_start + i]);
	return n;
}

/* K7: inductive dep */
static int k7_dep(dtype *Y, int n, dtype x0, dtype y0)
{
	int i;
	dtype x = x0;
	dtype y = y0;
	if (n <= 0)
		return 0;
	for (i = 0; i < n; i++) {
		dtype tmp = x + y;
		Y[i] = tmp;
		x = y;
		y = tmp;
	}
	return n;
}

/* Compose ref_out0 / ref_out1 like write_ref_out */
static void l1_all_ref(const dtype *in0, const dtype *in1, const dtype *k2_src,
		       dtype *ref0, dtype *ref1)
{
	int off = 0;

	k1_simple(in0, ref0 + off, IN_LEN_K1, SCALAR);
	off += IN_LEN_K1;

	k2_compute(k2_src, ref0 + off, IN_LEN_K2, ADDR_START_K2);
	off += IN_LEN_K2;

	k7_dep(ref0 + off, IN_LEN_K7, INIT0, INIT1);

	k1_simple(in1, ref1, IN_LEN_K1, SCALAR);
}

#ifdef L1_REFERENCE_ONLY
/* Read the input image words needed by K1 and K2, then emit both streams. */
int main(void)
{
	dtype mb0[ADDR_START_K2 + IN_LEN_K2];
	dtype mb2[IN_LEN_K1];
	dtype ref0[REF0_LEN], ref1[REF1_LEN];
	int i;

	for (i = 0; i < ADDR_START_K2 + IN_LEN_K2; i++)
		if (scanf("%" SCNx32, &mb0[i]) != 1)
			return 1;
	for (i = 0; i < IN_LEN_K1; i++)
		if (scanf("%" SCNx32, &mb2[i]) != 1)
			return 1;

	l1_all_ref(mb0, mb2, mb0, ref0, ref1);
	for (i = 0; i < REF0_LEN; i++)
		printf("%08" PRIx32 "\n", ref0[i]);
	for (i = 0; i < REF1_LEN; i++)
		printf("%08" PRIx32 "\n", ref1[i]);
	return 0;
}
#else

// ============================================================================
// 3. Test
// ============================================================================

static uint32_t g_seed = 1u;

static uint32_t next_rand(void)
{
	g_seed = g_seed * 1103515245u + 12345u;
	return g_seed;
}

static dtype linear_word(unsigned bank, unsigned idx)
{
	return (dtype)((bank << 28) + 0x01230000u + idx);
}

static void fill_bank(dtype *dst, unsigned bank, int n)
{
	int i;
	for (i = 0; i < n; i++) {
		if (DATA_DISTRIBUTION == 0)
			dst[i] = linear_word(bank, (unsigned)i);
		else
			dst[i] = (dtype)next_rand();
	}
}

static int check_vec(const char *name, const dtype *got, const dtype *exp, int n)
{
	int i;
	int errors = 0;

	for (i = 0; i < n; i++) {
		if (got[i] != exp[i]) {
			printf("FAIL: %s[%d]=%08x expected %08x\n",
			       name, i, (unsigned)got[i], (unsigned)exp[i]);
			errors++;
		}
	}
	return errors;
}

int test_l1_all(void)
{
	dtype mb0[1024];
	dtype mb2[1024];
	dtype ref0[REF0_LEN];
	dtype ref1[REF1_LEN];
	dtype got0[REF0_LEN];
	dtype got1[REF1_LEN];
	int errors = 0;
	uint64_t cycle0, cycle1;

	printf("test_l1_all: DATA_DISTRIBUTION=%d (%s)\n",
	       DATA_DISTRIBUTION,
	       DATA_DISTRIBUTION == 0 ? "linear" : "random");

	g_seed = 1u;
	memset(mb0, 0, sizeof(mb0));
	memset(mb2, 0, sizeof(mb2));
	fill_bank(mb0, 0, 1024);
	fill_bank(mb2, 2, 1024);

	/* expect */
	l1_all_ref(mb0, mb2, mb0, ref0, ref1);

	/* DUT: same compose (timed) */
	memset(got0, 0, sizeof(got0));
	memset(got1, 0, sizeof(got1));
	cycle0 = perf_monitor_start();
	l1_all_ref(mb0, mb2, mb0, got0, got1);
	cycle1 = perf_monitor_end();

	errors += check_vec("ref_out0", got0, ref0, REF0_LEN);
	errors += check_vec("ref_out1", got1, ref1, REF1_LEN);

	/* sanity: linear K1 ch0 first word */
	if (DATA_DISTRIBUTION == 0) {
		dtype e0 = (dtype)(0x01230000u + SCALAR);
		if (ref0[0] != e0) {
			printf("FAIL: K1[0]=%08x expected %08x\n",
			       (unsigned)ref0[0], (unsigned)e0);
			errors++;
		}
		if (ref0[IN_LEN_K1 + IN_LEN_K2] != 2u) {
			printf("FAIL: K7[0] expected 2\n");
			errors++;
		}
	}

	printf("ref_out0 len=%d (K1=%d K2=%d K7=%d); ref_out1 len=%d\n",
	       REF0_LEN, IN_LEN_K1, IN_LEN_K2, IN_LEN_K7, REF1_LEN);
	printf("cycle dut: %llu\n", (unsigned long long)(cycle1 - cycle0));
	if (errors == 0)
		printf("test_l1_all: PASS\n");
	else
		printf("test_l1_all: FAIL (%d errors)\n", errors);
	return errors;
}

// ============================================================================
// 4. Run
// ============================================================================

int main(void)
{
	return test_l1_all() == 0 ? 0 : 1;
}
#endif

// ============================================================================
// EoF
// ============================================================================
