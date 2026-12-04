#include <stdint.h>
#include <stdio.h>

/* GPUDirect page intake, int32 only.
 * word = PRMT(in0, 0, ctl=0x0123)  byte reverse
 * n_valid = POPC(mask)
 * On-chip UASM repeats the same op N_REP times (see .v) for throughput.
 */
static uint32_t prmt_b32(uint32_t in0, uint32_t in1, uint32_t ctl)
{
	uint32_t out;
	int i;

	out = 0;
	for (i = 0; i < 4; i++) {
		unsigned sel = (ctl >> (i * 4)) & 0xfu;
		uint32_t src = (sel & 4u) ? in1 : in0;
		uint32_t b = (src >> ((sel & 3u) * 8u)) & 0xffu;
		if (sel & 8u)
			b = (b & 0x80u) ? 0xffu : 0u;
		out |= b << (i * 8);
	}
	return out;
}

static int popc_u(uint32_t v)
{
	int c;
	int i;

	c = 0;
	for (i = 0; i < 32; i++)
		c += (int)((v >> i) & 1u);
	return c;
}

int main(void)
{
	uint32_t word = prmt_b32(0x01020304u, 0u, 0x0123u);
	int n_valid = popc_u(0x000000a5u);

	if (word != 0x04030201u || n_valid != 4) {
		printf("FAIL ah32 %08x %d\n", word, n_valid);
		return 1;
	}
	printf("PASS ah32_kv_page\n");
	return 0;
}
