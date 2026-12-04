#include "coral_host.h"

int main(void) {
  uint64_t t0, t1;
  uint32_t word;
  int n_valid;
  t0 = rd_cycles();
  word = __builtin_bswap32(0x01020304u);
  n_valid = __builtin_popcount(0x000000a5u);
  t1 = rd_cycles();
  printf("cycle dut %llu\n", (unsigned long long)(t1 - t0));
  if (word != 0x04030201u || n_valid != 4) {
    printf("FAIL ah32 %08x %d\n", word, n_valid);
    return 1;
  }
  printf("PASS ah32_kv_page\n");
  return 0;
}
