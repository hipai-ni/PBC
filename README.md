# PBC: Poly Benchmark for Cores

计算核作为芯片的基本单元，不能只看峰值物理算力。PBC 在单核或片上近存条件下，对多种架构的同一批常见算子做周期精确测试与归一化对比。所有用例以同一套 C 参考校验正确性，各平台按自身特点独立优化，再按统一工作量换算为单核等效周期。

> 说明：当前仍在持续完善，部分用例的测试数值存在异常，正在陆续排查与修正。

## 评测说明

- **测试范围**
  - UPU、CoralNPU、GPU smem 与 Gemmini 驻留测试均把数据放在片上本地存储，隔离片外访存
  - Gemmini 端到端与 GPU full 包含实际的访存、DMA 搬运或打包开销
- **计时方式**
  - UPU：软件仿真周期计数
  - RISC-V（CoralNPU / Gemmini）：`rdcycle` 与仿真周期计数
  - GPU：片上用 `clock64()`，NVIDIA full 用 `ncu`，AMD full 按 `hipEvent` 耗时与核后频率折算
- **指标折算**
  - 非矩阵算子：UPU 与 GPU smem 折算为单核等效周期，CoralNPU 按原始仿真周期除以工作量计算
  - 矩阵与大模型算子：UPU（内置矩阵单元 TPU）与 GPU（TC / WMMA）按峰值折算到单 MAC，小字为利用率 MFU
  - Gemmini：主数为 Rocket 标量端到端周期，小字为 RoCC 端到端周期，括号内为阵列利用率 MFU
  - 总表目前只比周期与利用率，暂未折算频率和面积
- **优化状态**
  - UPU（HiPAI 计算核）：目前以 AI 辅助编码为主，未开 DLP / TLP，约 1/3 经人工调优；仿真模型与编程工具由 HiPAI 另行提供
  - GPU 与 CoralNPU：CUDA / HIP 与 RVV 向量化均结合人工与 AI 做过优化
  - Gemmini：以标量 C 基线为主，12 个算子接入了 16×16 RoCC 阵列

## 性能总表（94 用例）

> 数值为单核等效周期（越低表示效率越高）；10 个矩阵与大模型算子（`ah16`、`ah23`–`ah28`、`ah33`–`ah35`）的 UPU 与 GPU 列按矩阵峰值折算，小字百分比为 MFU。GPU 片上 smem 与整卡多实现明细见 `benchmark_table.md`，优化记录见各自 `doc/optimization.md`。

### L1（基础微基准，10 例）

| 用例 | UPU | Coral S+V+T | Gemmini | 5060 Blackwell | AMD RDNA 4 |
|---|---:|---:|---:|---:|---:|
| l1_simple | 2.00 | 2.75 | 9.75 | 8.56 | 8.15 |
| l1_compute | 4.00 | 2.75 | 12.81 | 8.35 | 8.15 |
| l1_branch1 | 2.00 | 13.50 | 11.34 | 8.10 | 8.43 |
| l1_branch2 | 3.00 | 16.75 | 19.25 | 48.14 | 32.26 |
| l1_mlayer | 2.00 | 0.930 | 11.02<br><sub>RoCC&nbsp;2.03&nbsp;(67%)</sub> | 2.76 | 5.65 |
| l1_branch3 | 3.21 | 18.93 | 20.20 | 62.03 | 82.61 |
| l1_dep | 1.00 | 4.78 | 7.78 | 4.12 | 4.87 |
| l1_dep2_safesoftmax | 12.47 | 257 | 260.4 | 32.70 | 34.91 |
| l1_indirect | 8.57 | 30.34 | 21.19 | 15.28 | 12.42 |
| l1_all | 17.08 | 8.69 | - | - | - |

### AIHot FP32（AI 热点算子，35 例）

| 用例 | UPU | Coral S+V+T | Gemmini | 5060 Blackwell | AMD RDNA 4 |
|---|---:|---:|---:|---:|---:|
| ah01_ew_add | 2.00 | 1.688 | 12.88<br><sub>RoCC&nbsp;70.1</sub> | 12.55 | 12.28 |
| ah02_scaling | 3.00 | 1.562 | 11.13<br><sub>RoCC&nbsp;59.1</sub> | 8.56 | 8.15 |
| ah03_ew_silu | 5.00 | 259.6 | 262.6 | 19.45 | 25.51 |
| ah04_swiglu | 6.00 | 306.6 | 258.3 | 25.50 | 28.60 |
| ah05_reduce | 4.00 | 121.7 | 6.48<br><sub>RoCC&nbsp;15.4</sub> | 11.97 | 13.43 |
| ah06_argmax | 9.00 | 127.6 | 14.89 | 21.11 | 36.46 |
| ah07_cumsum | 2.00 | 14.5 | 10.88 | 50.15 | 65.37 |
| ah08_rmsnorm | 12.53 | 10.21 | 33.29 | 17.97 | 22.85 |
| ah09_rewards | 3.00 | 1529 | 40.05 | 25.17 | 33.66 |
| ah10_transpose | 4.27 | 1.679 | 8.46 | 18.81 | 16.91 |
| ah11_rope | 5.00 | 2.337 | 10.68 | 13.36 | 12.17 |
| ah12_causal_mask | 2.00 | 1.434 | 8.95 | 8.20 | 11.26 |
| ah13_gather | 2.24 | 0.5718 | 6.86 | 9.52 | 9.20 |
| ah14_index_add | 7.06 | 2.254 | 13.56 | 38.55 | 392.2 |
| ah15_gemv | 2.54 | 84.31 | 12.27<br><sub>RoCC&nbsp;21.95&nbsp;(5.2%)</sub> | 31.44 | 45.81 |
| ah16_gemm | 1.00<br><sub>TPU&nbsp;100%</sub> | 27.16 | 12.16<br><sub>RoCC&nbsp;7.33&nbsp;(65%)</sub> | 1.06<br><sub>TC&nbsp;94%</sub> | 1.56<br><sub>WMMA&nbsp;64%</sub> |
| ah17_maxpool2d | 10.00 | 32.44 | 29.45 | 13.19 | 13.12 |
| ah18_safety_softmax | 12.47 | 257 | 260.4 | 32.70 | 34.91 |
| ah19_online_softmax | 18.25 | 83.75 | 292.9 | 67.35 | 47.19 |
| ah20_topk | 38.69 | 79 | 154.7 | 58.92 | 50.66 |
| ah21_turboquant | 34.00 | 83.5 | 169.5 | 25.66 | 17.91 |
| ah22_gaussian | 12.00 | 413.9 | 439.3 | 45.13 | 72.86 |
| ah23_convolution | 3.33<br><sub>TPU&nbsp;30%</sub> | 17.72 | 23.75<br><sub>RoCC&nbsp;21.56&nbsp;(70%)</sub> | 2.98<br><sub>TC&nbsp;34%</sub> | 8.02<br><sub>WMMA&nbsp;12%</sub> |
| ah24_bp | 2.44<br><sub>TPU&nbsp;41%</sub> | 18.5 | 13.17<br><sub>RoCC&nbsp;6.52&nbsp;(36%)</sub> | 1.05<br><sub>TC&nbsp;95%</sub> | 1.58<br><sub>WMMA&nbsp;63%</sub> |
| ah25_flash_attn | - | 141.2 | 19.52 | 3.23<br><sub>TC&nbsp;31%</sub> | 13.93<br><sub>WMMA&nbsp;7.2%</sub> |
| ah26_kvcache_attn | - | 24.5 | 20.13 | 31.31<br><sub>TC&nbsp;3.2%</sub> | 107.6<br><sub>WMMA&nbsp;0.9%</sub> |
| ah27_mha_prefill | 1.74<br><sub>TPU&nbsp;57%</sub> | 268.8 | 13.46 | 1.77<br><sub>TC&nbsp;56%</sub> | 3.94<br><sub>WMMA&nbsp;25%</sub> |
| ah28_mla | 2.22<br><sub>TPU&nbsp;45%</sub> | 1123 | 13.23<br><sub>RoCC&nbsp;12.34</sub> | 2.26<br><sub>TC&nbsp;44%</sub> | 6.61<br><sub>WMMA&nbsp;15%</sub> |
| ah29_mhc | 10.70 | 3.069e+04 | 11875.1 | 1104.4 | 1202.4 |
| ah30_engram | 56.00 | 744 | 539.3 | 40.69 | 45.02 |
| ah31_block_scale | 9.00 | 57.5 | 84.25 | 12.60 | 8.35 |
| ah32_kv_page | 6.00 | 5.5 | 287.5 | 17.81 | 16.13 |
| ah33_mha_decode | 7.31<br><sub>TPU&nbsp;14%</sub> | 343.1 | 9.50 | 15.14<br><sub>TC&nbsp;6.6%</sub> | 51.34<br><sub>WMMA&nbsp;1.9%</sub> |
| ah34_mla_decode | 9.27<br><sub>TPU&nbsp;11%</sub> | - | 14.71 | 6.26<br><sub>TC&nbsp;16%</sub> | 27.31<br><sub>WMMA&nbsp;3.7%</sub> |
| ah35_flashmla_decode | 9.90<br><sub>TPU&nbsp;10%</sub> | - | - | - | - |

### Case World（通用工程算法，37 例）

| 用例 | UPU | Coral S+V+T | Gemmini | 5060 Blackwell | AMD RDNA 4 |
|---|---:|---:|---:|---:|---:|
| cw01_narcissus | 0.89 | 9.28 | 15.57 | 15.39 | 19.16 |
| cw02_times_table | 2.00 | 6.95 | 8.82 | 8.40 | 5.80 |
| cw03_relu | 2.00 | 14.50 | 11.44 | 8.95 | 8.16 |
| cw04_clip0_1 | 3.00 | 15.50 | 18.84 | 9.58 | 8.24 |
| cw05_topk | 56.00 | 125.5 | 145.0 | 71.80 | 98.58 |
| cw06_bfs | 64.50 | 194.3 | 175.3 | 683.6 | 1158.8 |
| cw07_dfs | 176.0 | 183.3 | 249.8 | 1089.9 | 1491.0 |
| cw08_binsearch | 50.00 | 53.50 | 80.50 | 538.0 | 544.7 |
| cw09_cordic | 243.0 | 2037.0 | 27.47 | 515.9 | 704.7 |
| cw10_spmv | 10.00 | 54.33 | 36.25<br><sub>RoCC&nbsp;368.0</sub> | 141.2 | 141.5 |
| cw11_spmm | 16.00 | - | 47.93<br><sub>RoCC&nbsp;192.1</sub> | 29.88 | 36.80 |
| cw12_stencil | 6.00 | 134.0 | 59.36 | 48.89 | 24.33 |
| cw13_dgeev | 16.00 | 578.0 | 3114.3 | 3944.2 | 8183.8 |
| cw14_lin_interp | 16.00 | 363.1 | 31.83 | 5.03 | 6.22 |
| cw15_lagrange | 15.00 | 272.5 | 68.33 | 2.25 | 1.90 |
| cw16_lsq_linear | 6.00 | 30.67 | 38.88 | 17.85 | 15.71 |
| cw17_solve3 | 24.00 | - | 1358.0 | 493.4 | 396.9 |
| cw18_warp_affine | 48.00 | - | 120.4 | 40.31 | 21.33 |
| cw19_maxpool1d | 4.00 | - | 18.56 | 27.29 | 20.16 |
| cw20_maxpool2d | 6.00 | 139.0 | 124.5 | 33.24 | 42.29 |
| cw21_l2dist | 2.00 | - | 19.09 | 19.43 | 26.93 |
| cw23_search_topk | 42.00 | - | 124.0 | 69.30 | 98.30 |
| cw24_batchnorm | 4.00 | 18.19 | 28.19 | 8.17 | 8.11 |
| cw25_rle_enc | 20.00 | 22.40 | 15.94 | 246.7 | 437.1 |
| cw26_rle_dec | 9.00 | - | 25.00 | 62.03 | 84.52 |
| cw27_rle2d_enc | 18.00 | - | 86.42 | 122.2 | 205.4 |
| cw28_rs_enc | 8.00 | 385.7 | 334.5 | 320.7 | 589.0 |
| cw29_rs_dec | 18.00 | - | 154.5 | 237.7 | 377.1 |
| cw30_fir | 5.00 | 67.33 | 70.81<br><sub>RoCC&nbsp;112.9</sub> | 70.00 | 177.9 |
| cw31_kalman | 44.00 | 331.5 | 83.75 | 40.48 | 83.30 |
| cw32_huff_enc | 726.9 | - | 1145.5 | 12548.1 | 23788.1 |
| cw33_huff_dec | 48.00 | - | 86.50 | 553.5 | 884.9 |
| cw34_pkt_proc | 24.00 | 62.25 | 73.00 | 1524.9 | 1438.4 |
| cw35_bpc | 13.42 | 157.0 | 307.6 | 138.5 | 131.4 |
| cw36_matadd | 2.00 | 2.81 | 9.00 | 12.63 | 12.12 |
| cw37_knn | 32.00 | 138.4 | 152.7 | 45.79 | 89.73 |
| cw38_gauss_elim | 24.00 | 3649.0 | 2697.0 | 1489.2 | 3611.5 |

### CoreMark（CPU 基准子集，5 例）

| 用例 | UPU | Coral S+V+T | Gemmini | 5060 Blackwell | AMD RDNA 4 |
|---|---:|---:|---:|---:|---:|
| cm00_full | 10.25 | - | - | - | - |
| cm01_M1 | 3.00 | - | - | - | - |
| cm02_M2 | 2.00 | - | - | - | - |
| cm03_M3 | 15.00 | - | - | - | - |
| cm04_M4 | 15.00 | - | - | - | - |

### TSVC（向量化基准子集，7 例）

| 用例 | UPU | Coral S+V+T | Gemmini | 5060 Blackwell | AMD RDNA 4 |
|---|---:|---:|---:|---:|---:|
| ts001_s000 | 2.00 | - | - | - | - |
| ts062_s255 | 3.00 | - | - | - | - |
| ts076_s279 | 24.00 | - | - | - | - |
| ts088_s2111 | 43.71 | - | - | - | - |
| ts109_s341 | 3.00 | - | - | - | - |
| ts131_s491 | 3.00 | - | - | - | - |
| ts150_vdotr | 2.00 | - | - | - | - |

> Gemmini 括号内 MFU 对应驻留或大规格调用（`l1_mlayer`、`ah15_gemv` 为 32 批片上驻留，`ah16_gemm` 为 `128³`，`ah23_convolution` 为 `OC128`，`ah24_bp` 为 `M64`）。

## 测试平台与评测模式

| 平台 | 硬件与规模 | 工具链 / 模型 | 覆盖与校验 |
|---|---|---|---|
| **UPU** | 按用例配置 ALU / TPU | 软件仿真 | 92/94 |
| **CoralNPU** | RISC-V（标量 + RVV VLEN=128 [32bit×4] + 16×16 VME 张量） | 仿真模型 | 69/94 |
| **Gemmini** | Rocket RV64GC + 16×16 INT8 脉动阵列 | Verilator 仿真 | 80/94 |
| **5060 Blackwell** | RTX 5060 Ti，36 SM / 4608 Core | CUDA 12.9，`ncu` | 80/94，182/183 通过¹ |
| **AMD RDNA 4** | RX 9060 XT，16 WGP / 2048 SP | ROCm 7.14.0 | 80/94，182/182 通过 |

> ¹ `ah22_gaussian` 整卡模式有 2 个抽样点误差 `4.8e-5`。

| 平台 | 模式 | 计时与说明 |
|---|---|---|
| **UPU** | 片上仿真 | 稳态周期 × 等效 ALU 数；矩阵算子按 TPU 峰值折算并附 MFU |
| **CoralNPU** | `S` / `S+V` / `S+V+T` | 标量、RVV、VME 仿真周期按工作量折算 |
| **Gemmini** | `Rocket S` / `RoCC` | Rocket 标量端到端周期/项；小字为 RoCC 端到端周期，5 个矩阵/卷积用例括号内为阵列 MFU |
| **5060 Blackwell** | `smem` | 单 SM（128 核）片上 SMEM，`clock64()` × 128 |
| **5060 Blackwell** | `full` | 36 SM 满载，`ncu` 硬件计数（附 `cudaEvent` 耗时），矩阵算子按 TC 峰值折算并附 MFU |
| **AMD RDNA 4** | `smem` | 单 WGP（128 核）片上 LDS，`clock64()` × 128 |
| **AMD RDNA 4** | `full` | 16 WGP 满载，`hipEvent` 耗时按核后频率折算，矩阵算子按 WMMA 峰值折算并附 MFU |

**架构选型**：PBC 覆盖通用可编程计算核，GPGPU 路线选取 NVIDIA Blackwell 与 AMD RDNA 4，RISC-V 路线选取 CoralNPU 与 Gemmini。专用定制 DSA（CPU + ASIC）难以覆盖超过 1/10 的算子且面积效率低，未列入；开源 GPGPU [ventus-gpgpu-verilog](https://github.com/THU-DSP-LAB/ventus-gpgpu-verilog) 目前仅有 5 个用例数据且性能偏低，同样未列入。

## 用例分组与目录结构

| 套件 | 数量 | 说明 | 参考路径 |
|---|---:|---|---|
| `l1` | 10 | 基础微基准（计算、控制流、依赖与间接访存） | `ref_c/l1/` |
| `aihot_fp32` | 35 | 常见 AI 与大模型热点算子 | `ref_c/aihot_fp32/` |
| `case_world` | 37 | 通用工程算法（压缩解压缩、图算法、科学计算、信号处理、通信协议等） | `ref_c/case_world/` |
| `coremark` | 5 | CPU 基准算子子集 | - |
| `tsvc` | 7 | 向量化基准子集（源码含 151 例） | `ref_c/tsvc/` |

> 当前性能总表覆盖上述 94 个用例；CoreMark 与 TSVC 的跨平台数据正在补充接入中。

```text
.
├── README.md                  # 项目说明、核心性能总表与运行方式
├── benchmark_table.md         # 80 用例完整性能总表（含片上与整卡多实现明细）
├── ref_c/                     # C 参考实现与用例清单（cases.json、l1/、aihot_fp32/、case_world/）
├── GPGPU_Nvidia/              # NVIDIA CUDA 实现
│   ├── doc/optimization.md    # 算子优化记录
│   ├── src/                   # gpu_bench.cuh 与 79 个 .cu 源码
│   └── run/
│       ├── scripts/           # build_and_run.py 编译运行脚本
│       └── log/               # 汇总表、原始数据与 cases/ 逐用例日志
├── GPGPU_AMD/                 # AMD HIP 实现（目录结构与 GPGPU_Nvidia 一致）
├── CoralNPU/                  # CoralNPU 实现与仿真日志
└── Gemmini/                   # Gemmini（Rocket + 16×16 RoCC）实现与仿真日志
```

## 运行方式

脚本仅依赖 Python 3 标准库，支持 Linux / Windows 本地编译运行，结果输出至各自 `run/log/<run_id>/`（含汇总与逐用例 `.log`）：

```bash
# NVIDIA GPU（需安装 CUDA Toolkit + GCC / MSVC，可选 ncu）
python3 GPGPU_Nvidia/run/scripts/build_and_run.py --cases all --tiers smem,full --tag local_nv
python3 GPGPU_Nvidia/run/scripts/build_and_run.py --cases l1_simple,ah16_gemm --tiers smem,full --ncu off --tag quick_nv

# AMD GPU（需安装 ROCm / HIP SDK + Clang / hipBLAS，按本机显卡调整 --arch）
python3 GPGPU_AMD/run/scripts/build_and_run.py --arch gfx1200 --cases all --tiers smem,full --tag local_amd
python3 GPGPU_AMD/run/scripts/build_and_run.py --arch gfx1200 --cases l1_simple,ah16_gemm --tiers smem,full --tag quick_amd

# Gemmini（查看已注册用例 / 运行本地单程序冒烟，详见 Gemmini/README.md）
python3 Gemmini/run/scripts/run_gemmini.py --list
(cd Gemmini && ./run.sh --dim 16)
```
