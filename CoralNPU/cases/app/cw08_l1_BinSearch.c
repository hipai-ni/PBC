// ---------------------------------------------------------------------------
// Description:
//     源自 dv/tc/ref_c/case_world/l1_case_world.c（BinSearch）。
//     原 C 整数二分查找：命中返回下标，否则返回 -1；允许重复值，返回
//     原 lo/hi/mid 序列首次命中的下标。n=0 不访问数组，不使用哨兵。
//     当前 UPU case 的 MB0 布局支持运行时 n=0..32，数组按有符号整数排序。
// Revision:
//     保留原算法；本次仅校正合同注释，不新增行为版本。
// ToDo:
//     无。C 正确性与 UPU 事务、内存及终止验收分别检查。
// ---------------------------------------------------------------------------

// ============ 1. 原 C 查找循环 ============
int BinSearch(const int *a, int n, int key)
{
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (a[mid] == key) return mid;
        if (a[mid] < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

/* ---- freestanding selftest (rdcycle latency) ---- */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "perf_monitor.h"

int main(void)
{
    int a[8] = {1, 3, 5, 7, 9, 11, 13, 15};
    int hit, miss;
    uint64_t t0, t1;
    int fail = 0;

    t0 = perf_monitor_start();
    hit = BinSearch(a, 8, 7);
    miss = BinSearch(a, 8, 8);
    t1 = perf_monitor_end();
    if (!(hit == 3 && miss == -1))
        fail = 1;
    printf("LAT l1_BinSearch cycles=%u\n", (unsigned)(t1 - t0));
    printf(fail ? "l1_BinSearch: FAIL\n" : "l1_BinSearch: PASS\n");
    return fail;
}
