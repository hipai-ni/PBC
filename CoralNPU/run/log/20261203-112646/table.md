# l1 与 case_world 三套硬件

格子是自测里 kernel 的周期。数值越小越快。
括号是加速比：向量相对标量，张量相对向量。大于 1 表示这一列更快。
标量关闭自动向量化。向量和张量使用同一份源码，向量模型允许编译器发出 RVV。
这些用例没有 vtfmm，张量模型执行的是向量那一份程序。

| 用例名 | 结果 | 标量周期 | 向量周期(vs scalar) | 张量周期(vs vector) |
| --- | --- | ---: | ---: | ---: |
| l1_all | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| l1_simple | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| l1_compute | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| l1_compute_upc | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| l1_branch1 | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| l1_branch1_0 | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| l1_branch2 | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| l1_mlayer | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| l1_branch3 | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| l1_dep | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| l1_indirect | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw01_NarcissusNumber | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw02_l1_times_table | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw03_l1_relu | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw04_l1_clip0_1 | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw05_topk | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw06_BFS | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw07_DFS | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw08_l1_BinSearch | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw09_CORDIC | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw_int_selftest | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw10_SpMV | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw12_Stencil | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw13_dgeev | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw14_linear_interpolation | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw15_lagrange_interpolation | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw16_least_square_linear | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw20_MaxPool2D | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw24_BatchNorm | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw25_rleEncode | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw28_ReedSolomon_encode | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw30_fir_lowpass | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw31_kalman_filter | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
| cw34_packet_proc | scalar build fail; vector build fail; tensor no vector elf | - | - | - |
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

