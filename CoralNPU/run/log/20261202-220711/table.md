# 三套硬件净吞吐

单位是周期/输出（cycle_dut / outputs）。数值越小越快。
括号里是加速比：向量相对标量，张量相对向量。大于 1 表示这一列更快。
计时区间是各用例里的 kernel 调用。

| 用例名 | 标量吞吐 | 向量吞吐(vs scalar) | 张量吞吐(vs vector) |
| --- | ---: | ---: | ---: |
| ah01_ew_add | 11.25 | 1.688(6.7x) | 1.688(1.0x) |
| ah02_scaling | 10.34 | 1.562(6.6x) | 1.562(1.0x) |
| ah03_ew_silu | 304.3 | 259.6(1.2x) | 259.6(1.0x) |
| ah04_swiglu | 321.5 | 306.6(1.0x) | 306.6(1.0x) |
| ah05_reduce | 265.5 | 121.7(2.2x) | 121.7(1.0x) |
| ah06_argmax | 178 | 127.6(1.4x) | 127.6(1.0x) |
| ah07_cumsum | 14.5 | 14.5(1.0x) | 14.5(1.0x) |
| ah08_rmsnorm | 31.06 | 10.21(3.0x) | 10.21(1.0x) |
| ah09_rewards | 1529 | 1529(1.0x) | 1529(1.0x) |
| ah10_transpose | 8.278 | 1.679(4.9x) | 1.679(1.0x) |
| ah11_rope | 14.35 | 2.337(6.1x) | 2.337(1.0x) |
| ah12_causal_mask | 2.457 | 1.434(1.7x) | 1.434(1.0x) |
| ah13_gather | 4.212 | 0.5718(7.4x) | 0.5718(1.0x) |
| ah14_index_add | 13.93 | 2.254(6.2x) | 2.254(1.0x) |
| ah15_gemv | 218.1 | 84.31(2.6x) | 84.31(1.0x) |
| ah16_gemm | 218.2 | 27.16(8.0x) | 27.16(1.0x) |
| ah17_maxpool2d | 33.19 | 32.44(1.0x) | 32.44(1.0x) |
| ah18_delta | 10.25 | 4.125(2.5x) | 4.125(1.0x) |
| ah18_safety_softmax | 299.1 | 257(1.2x) | 257(1.0x) |
| ah19_online_softmax | 83.75 | 83.75(1.0x) | 83.75(1.0x) |
| ah20_topk | 79.5 | 79(1.0x) | 79(1.0x) |
| ah21_turboquant | 83.5 | 83.5(1.0x) | 83.5(1.0x) |
| ah22_gaussian | 413.9 | 413.9(1.0x) | 413.9(1.0x) |
| ah23_convolution | 244.9 | 17.72(13.8x) | 17.72(1.0x) |
| ah24_bp | 116 | 36.54(3.2x) | 18.5(2.0x) |
| ah25_attn | 91.25 | 58.5(1.6x) | 58.5(1.0x) |
| ah25_dot | 16.75 | 16.75(1.0x) | 16.75(1.0x) |
| ah25_flash_attn | 155.8 | 141.2(1.1x) | 141.2(1.0x) |
| ah25_flatten_attn | 155.8 | 141.2(1.1x) | 141.2(1.0x) |
| ah25_mac | 2.75 | 2.75(1.0x) | 2.75(1.0x) |
| ah26_kvcache | 24.5 | 24.5(1.0x) | 24.5(1.0x) |
| ah26_kvcache_attn | 24.5 | 24.5(1.0x) | 24.5(1.0x) |
| ah27_mha_pipe | 3178 | 3174(1.0x) | 4343(0.7x) |
| ah27_mha_pipe_rr | 3284 | 3280(1.0x) | 4449(0.7x) |
| ah27_mha_prefill | 1952 | 269.1(7.3x) | 268.8(1.0x) |
| ah27_mha_scalar | 1673 | 1673(1.0x) | 1673(1.0x) |
| ah27_mha_svt | 2651 | 2647(1.0x) | 3829(0.7x) |
| ah28_mla_pipe | 762.5 | 762.5(1.0x) | 1123(0.7x) |
| ah29_mhc | 3.069e+04 | 3.069e+04(1.0x) | 3.069e+04(1.0x) |
| ah30_engram | 744 | 744(1.0x) | 744(1.0x) |
| ah31_block_scale | 67.75 | 57.5(1.2x) | 57.5(1.0x) |
| ah32_kv_page | 5.5 | 5.5(1.0x) | 5.5(1.0x) |
| ah33_mha_decode | 2094 | 343.6(6.1x) | 343.1(1.0x) |

## 部署

- 标量：有 RVV 或 vtfmm 的用例用 cases/<用例>_scalar.c，其余用原 .c。头文件 cases/coral_scalar.h。编译选项 -march=rv32imf_zicsr_zifencei_zbb 和 -fno-tree-vectorize。仿真 core_mini_axi_sim。
- 向量：四个 vtfmm 用例用 cases/<用例>_vec.c，里面是长度 2 的 vfmacc。其余用原 .c 的 RVV。没有额外编译选项。仿真 rvv_core_mini_axi_sim。
- 张量：ah24_bp 用 cases/ah24_bp_tensor.c，一条 vtfmm 做外积。ah15、ah16、ah23 的 A 沿 K 连续，RVV 直接广播；vtfmm 要的是沿 M 的一列，每个 K 都要收集，这几个形状上更慢，所以张量模型仍跑向量程序。四个 1x2 的 vtfmm 用例仍是原来的调度。仿真 vme_core_mini_axi_sim。ah27_mha_prefill、ah33_mha_decode 要 1024KB。标量和向量的对应模型是 core_mini_highmem_axi_sim、rvv_core_mini_highmem_axi_sim。

「需改代码」表示源码含 RVV 或 vtfmm，编译选项去不掉这些指令。
「无大内存模型」表示该硬件没有 1024KB ITCM/DTCM 的仿真模型。
「vtfmm不可跑」表示 rvv 模型执行 vtfmm 会陷入。
「无输出个数」表示日志里有 cycle dut，但该用例没有输出个数，不能除出吞吐。

