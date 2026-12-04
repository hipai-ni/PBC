# l1 与 case_world 三套硬件

格子是自测里 kernel 的周期。数值越小越快。
括号是加速比：向量相对标量，张量相对向量。大于 1 表示这一列更快。
标量关闭自动向量化。向量和张量使用同一份源码，向量模型允许编译器发出 RVV。
这些用例没有 vtfmm，张量模型执行的是向量那一份程序。

| 用例名 | 结果 | 标量周期 | 向量周期(vs scalar) | 张量周期(vs vector) |
| --- | --- | ---: | ---: | ---: |
| l1_all | PASS | 556 | 556(1.0x) | 556(1.0x) |
| l1_simple | PASS | 151 | 151(1.0x) | 151(1.0x) |
| l1_compute | PASS | 145 | 145(1.0x) | 145(1.0x) |
| l1_compute_upc | PASS | 156 | 156(1.0x) | 156(1.0x) |
| l1_branch1 | PASS | 432 | 432(1.0x) | 432(1.0x) |
| l1_branch1_0 | PASS | 424 | 424(1.0x) | 424(1.0x) |
| l1_branch2 | PASS | 267 | 268(1.0x) | 268(1.0x) |
| l1_mlayer | PASS | 23841 | 23841(1.0x) | 23841(1.0x) |
| l1_branch3 | PASS | 284 | 284(1.0x) | 284(1.0x) |
| l1_dep | PASS | 153 | 153(1.0x) | 153(1.0x) |
| l1_indirect | PASS | 971 | 971(1.0x) | 971(1.0x) |
| cw01_NarcissusNumber | PASS | 8349 | 8349(1.0x) | 8349(1.0x) |
| cw02_l1_times_table | PASS | 146 | 146(1.0x) | 146(1.0x) |
| cw03_l1_relu | PASS | 58 | 58(1.0x) | 58(1.0x) |
| cw04_l1_clip0_1 | PASS | 62 | 62(1.0x) | 62(1.0x) |
| cw05_topk | PASS | 1246 | 1255(1.0x) | 1255(1.0x) |
| cw06_BFS | PASS | 780 | 777(1.0x) | 777(1.0x) |
| cw07_DFS | PASS | 731 | 733(1.0x) | 733(1.0x) |
| cw08_l1_BinSearch | PASS | 107 | 107(1.0x) | 107(1.0x) |
| cw09_CORDIC | PASS | 4074 | 4074(1.0x) | 4074(1.0x) |
| cw_int_selftest | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw10_SpMV | PASS | 163 | 163(1.0x) | 163(1.0x) |
| cw12_Stencil | PASS | 134 | 134(1.0x) | 134(1.0x) |
| cw13_dgeev | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw14_linear_interpolation | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw15_lagrange_interpolation | PASS | 545 | 545(1.0x) | 545(1.0x) |
| cw16_least_square_linear | PASS | 92 | 92(1.0x) | 92(1.0x) |
| cw20_MaxPool2D | PASS | 139 | 139(1.0x) | 139(1.0x) |
| cw24_BatchNorm | PASS | 291 | 291(1.0x) | 291(1.0x) |
| cw25_rleEncode | PASS | 111 | 112(1.0x) | 112(1.0x) |
| cw28_ReedSolomon_encode | PASS | 5876 | 5785(1.0x) | 5785(1.0x) |
| cw30_fir_lowpass | PASS | 202 | 202(1.0x) | 202(1.0x) |
| cw31_kalman_filter | PASS | 663 | 663(1.0x) | 663(1.0x) |
| cw34_packet_proc | PASS | 249 | 249(1.0x) | 249(1.0x) |
| cw35_bitplane_compression | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw36_matadd | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw37_NearestNeigh | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw38_gaussian_elim | scalar build fail; vector build fail; tensor no vector elf | - | - | - |

## 部署

- 源码来自 app/l1 和 app/case_world，跳过 bak。没有 main、或依赖 math.h 的浮点宿主不在这张表里。
- 拷贝在 cases/app。相对路径的 perf_monitor.h 改成同目录头文件，周期计数来自 coral_host.h。
- 标量：-march=rv32imf_zicsr_zifencei_zbb -fno-tree-vectorize，仿真 core_mini_axi_sim。
- 向量：默认 march（含 zve32f），仿真 rvv_core_mini_axi_sim。
- 张量：同一份 ELF，仿真 vme_core_mini_axi_sim。
- 堆 2KB，在 DTCM。仿真周期上限 2000000。

