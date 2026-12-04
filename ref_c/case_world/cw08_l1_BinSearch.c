/* ============================================================================
 * File: cw08_l1_BinSearch.c
 * Description:
 *     Signed int32 binary search on a sorted ascending array a[0..n-1].
 *     Returns index of the first hit along the lo/hi/mid sequence, or -1 if absent.
 *     n <= 0 does not access the array and returns -1.
 * Revision:
 *     r0p0: Original integer binary search reference.
 *     r0p1: Fix UTF-8 comment encoding and expand standalone selftest. 2026/11/26
 * ============================================================================ */

#include <stdint.h>

int32_t BinSearch(const int32_t *a, int32_t n, int32_t key)
{
    int32_t lo = 0;
    int32_t hi = n - 1;
    while (lo <= hi) {
        int32_t mid = lo + (hi - lo) / 2;
        if (a[mid] == key) {
            return mid;
        }
        if (a[mid] < key) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return -1;
}

#if !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)
#include <limits.h>
#include <stdio.h>

int main(void)
{
    const int32_t a[16] = {
        INT32_MIN, -100, -15, -3, 0, 1, 3, 5,
        7, 9, 11, 13, 15, 42, 1000, INT32_MAX
    };
    int32_t i;
    int fail = 0;

    for (i = 0; i < 16; ++i) {
        if (BinSearch(a, 16, a[i]) != i) fail = 1;
    }
    if (BinSearch(a, 16, -99) != -1) fail = 1;
    if (BinSearch(a, 16, 8) != -1) fail = 1;
    if (BinSearch(a, 16, 2000) != -1) fail = 1;
    if (BinSearch(a, 0, 0) != -1) fail = 1;

    printf("BinSearch(int32, n=16): %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
#endif
