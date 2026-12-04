#include <stdint.h>
#include <stdio.h>

/* int32 block scale. No 4-bit pack.
 * amax = max |x[i]|
 * scale = index of the highest 1 in amax; 0 -> -1 (RTL writes 0xffffffff)
 * y[i] = x[i] << (30 - scale) when 0 <= scale <= 30, else x[i]
 */
static int flo_u(uint32_t v)
{
	int i;

	if (v == 0)
		return -1;
	for (i = 31; i >= 0; i--) {
		if ((v >> i) & 1u)
			return i;
	}
	return -1;
}

void block_scale_i(const int32_t *x, int n, int32_t *scale, int32_t *y)
{
	uint32_t amax;
	int i;
	int e;
	int sh;

	amax = 0;
	for (i = 0; i < n; i++) {
		int32_t s = x[i];
		uint32_t a = (uint32_t)(s < 0 ? -s : s);
		if (a > amax)
			amax = a;
	}
	e = flo_u(amax);
	if (e < 0)
		*scale = (int32_t)0xffffffffu;
	else
		*scale = e;
	if (e < 0 || e > 30)
		sh = 0;
	else
		sh = 30 - e;
	for (i = 0; i < n; i++)
		y[i] = (int32_t)((uint32_t)x[i] << (uint32_t)sh);
}

int main(void)
{
	int32_t x[4] = {1, 6, 3, 2};
	int32_t y[4];
	int32_t scale;

	block_scale_i(x, 4, &scale, y);
	if (scale != 2 || y[0] != 0x10000000 || y[1] != 0x60000000 ||
	    y[2] != 0x30000000 || y[3] != 0x20000000) {
		printf("FAIL ah31 %d %d %d %d %d\n", scale, y[0], y[1], y[2], y[3]);
		return 1;
	}
	printf("PASS ah31_block_scale\n");
	return 0;
}
