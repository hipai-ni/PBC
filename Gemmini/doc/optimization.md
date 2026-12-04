# Gemmini 实测与优化记录

归档结果来自 `swd/dx` 的 `GemminiRocketConfig` Verilator 仿真。该配置包含一颗 Rocket RV64GC 标量核和一座 `16×16` 脉动阵列，阵列支持 INT8 乘法、INT32 累加，理论峰值为 `256 MAC/拍`。平台适配后的新运行结果可按相同字段核对。 [端到端汇总](../run/log/summary.md) · [片上驻留与矩阵调用汇总](../run/log/normalized_summary.md)

## 端到端与分段计时

端到端（E2E）覆盖计时范围内的输入准备、RoCC 调用至完成和输出恢复。调用段从矩阵接口发起到 `gemmini_fence()` 返回，包含发令、DMA、阵列计算和等待。参考结果比较在计时区间之外。

| 用例与规格 | 有效工作量 | Rocket E2E（拍） | RoCC 准备／调用／恢复（拍） | RoCC E2E（拍） | 原始日志 |
| --- | ---: | ---: | ---: | ---: | --- |
| `l1_mlayer`，`M8/K16/N16` | 2,048 MAC | 22,563 | 3,043／553／552 | 4,148 | [Rocket](../run/log/cases/20261203_101020_4fea7d_phase_timing/l1_mlayer_scalar.sim.log) · [RoCC](../run/log/cases/20261203_101020_4fea7d_phase_timing/l1_mlayer_rocc.sim.log) |
| `ah15_gemv`，`M16/K16/N1` | 256 MAC | 3,141 | 4,537／638／445 | 5,620 | [Rocket](../run/log/cases/20261203_101020_4fea7d_phase_timing/ah15_gemv_scalar.sim.log) · [RoCC](../run/log/cases/20261203_101020_4fea7d_phase_timing/ah15_gemv_rocc.sim.log) |
| `ah23_convolution`，`N1/C16/OC128/10×18`，`3×3` valid | 2,359,296 MAC | — | 537,193／13,077／253,020 | 803,290 | [RoCC](../run/log/cases/20261203_163246_8c78bf_normalized_supplement/ah23_conv_full_128_rocc.sim.log) |

`l1_mlayer` 卸载后少用 18,415 拍。`ah15_gemv` 只有一列输出，输入定标和打包所需的 4,537 拍已超过同夹具的 Rocket 执行时间。`OC128` 卷积的 `im2col`、定标和输出恢复合计占 E2E 的 98.4%，分段结果将优化范围指向阵列调用两侧的数据处理。

## 片上驻留与矩阵吞吐

驻留批次从输入搬入完成计至批末 `fence`，输出搬出和恢复单独统计。原始驻留 `拍/项` 等于驻留拍数除以有效工作量。再乘阵列的 256 个 PE 即得 `PE·拍/项`。

- `l1_mlayer` 复用片上权重，连续执行 32 次 `M8/K16/N16`。65,536 MAC 用 385 拍，折合 `0.00587 拍/MAC` 或 `1.50 PE·拍/MAC`。输入准备与搬入 2,404 拍，输出搬出与恢复 21,909 拍。 [驻留日志](../run/log/cases/20261203_162152_62fdfc_normalized_pilot/l1_mlayer_onchip_rocc.sim.log)
- `ah01_ew_add` 批次含 960 个有效输出，驻留 1,074 拍，折合 `1.119 拍/输出` 或 `286.4 PE·拍/输出`。 [驻留日志](../run/log/cases/20261203_163317_fe3488_normalized_ewise/ah01_ew_add_onchip_rocc.sim.log)

矩阵调用用无量纲的 `1/MFU = 调用拍数 × 256 MAC/拍 ÷ 有效 MAC` 衡量峰值利用率。`64³` GEMM 的三次调用合计 10,253 拍，`1/MFU = 3.34`。`128³` GEMM 的两次调用合计 25,348 拍，`1/MFU = 1.55`。两档均使用预先准备的 INT8 输入和完整 INT32 输出，计时从调用到 `fence`，结果逐元素校验通过。 [64³ 日志](../run/log/cases/20261203_162152_62fdfc_normalized_pilot/ah16_gemm_full_64_rocc.sim.log) · [128³ 日志](../run/log/cases/20261203_162152_62fdfc_normalized_pilot/ah16_gemm_full_128_rocc.sim.log)

跨平台对比需先对齐精度、有效工作量和计时端点。GPU `smem` 档以单 SM 或单 WGP 的 128 个核折算 `核·拍/项`。Gemmini 的 `PE·拍/项` 以阵列 PE 计数，Rocket `拍/项` 采用单核 E2E，矩阵 `1/MFU` 使用阵列峰值。
