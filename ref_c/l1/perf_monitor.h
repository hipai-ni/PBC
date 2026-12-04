#ifndef PERF_MONITOR_H
#define PERF_MONITOR_H

#include <stdint.h>

/* Platform cycle counter (merged from cpu_cycle.h):
 *   RISC-V : rdcycle CSR
 *   x86    : RDTSCP + LFENCE
 *   AArch64: PMCCNTR_EL0 (needs PMU cycle counter enabled)
 *   ARM32  : PMCCNTR via CP15
 */

static inline uint64_t rd_cycles(void)
{
#if defined(__riscv)
	uint32_t c;

	__asm__ volatile("rdcycle %0" : "=r"(c));
	return (uint64_t)c;
#elif defined(__x86_64__) || defined(__i386__)
	unsigned int lo, hi;

	__asm__ volatile("rdtscp" : "=a"(lo), "=d"(hi) :: "ecx", "memory");
	__asm__ volatile("lfence" ::: "memory");
	return ((uint64_t)hi << 32) | (uint64_t)lo;
#elif defined(__aarch64__)
	uint64_t c;

	__asm__ volatile("mrs %0, pmccntr_el0" : "=r"(c));
	return c;
#elif defined(__arm__)
	uint32_t c;

	__asm__ volatile("mrc p15, 0, %0, c9, c13, 0" : "=r"(c));
	return (uint64_t)c;
#else
	return 0;
#endif
}

static inline uint64_t perf_monitor_start(void)
{
	return rd_cycles();
}

static inline uint64_t perf_monitor_end(void)
{
	return rd_cycles();
}

#endif /* PERF_MONITOR_H */
