# Gemmini 补测归一化

已通过 14 / 14 个规格。

片上驻留区间从搬入完成到批末 fence；`拍/单位` 为 256 PE 阵列原始拍数除以有效工作量，`PE·拍/单位 (×256 PE)` 按 16×16=256 个阵列 PE 折算（对矩阵算子等价于驻留 `1/MFU`；非矩阵算子请以 [实测汇总](summary.md) 中 Rocket 单标量核 `核·拍/项` 作为单核基线，避免拿未乘核数的阵列拍数直接对照单核指标）。矩阵调用区间包含发令、DMA、阵列计算和等待，已核定仿真器按 `1/MFU = 调用拍数 × 256 MAC/拍 ÷ 有效 MAC` 归一。分段未记录或仿真器峰值未核定时，相应栏显示为 —。

## 片上驻留

| 用例 | 规格 | 有效工作量 | 准备拍 | 驻留拍 | 恢复拍 | 拍/单位 | PE·拍/单位 (×256 PE) | 批次 |
|---|---|---|---|---|---|---|---|---|
| `l1_mlayer_onchip` | 32 x (M=8 K=16 N=16) resident matmul | 65,536 MAC | 2,404 | 385 | 21,909 | 0.00587463 | 1.50391 | [20261203_162152_62fdfc_normalized_pilot](cases/20261203_162152_62fdfc_normalized_pilot/l1_mlayer_onchip_rocc.sim.log) |
| `ah15_gemv_onchip` | 32 x (M=16 K=16 N=1) resident GEMV | 8,192 MAC | 4,218 | 620 | 17,111 | 0.0756836 | 19.375 | [20261203_163246_8c78bf_normalized_supplement](cases/20261203_163246_8c78bf_normalized_supplement/ah15_gemv_onchip_rocc.sim.log) |
| `ah05_reduce_onchip` | 15 x (32x32 FP32 row sum) resident batch | 15,360 item | 14,732 | 1,059 | 16,679 | 0.0689453 | 17.65 | [20261203_163317_fe3488_normalized_ewise](cases/20261203_163317_fe3488_normalized_ewise/ah05_reduce_onchip_rocc.sim.log) |
| `ah01_ew_add_onchip` | 15 x (N=64 FP32 elementwise add) resident batch | 960 item | 1,360 | 1,074 | 30,437 | 1.11875 | 286.4 | [20261203_163317_fe3488_normalized_ewise](cases/20261203_163317_fe3488_normalized_ewise/ah01_ew_add_onchip_rocc.sim.log) |
| `cw10_spmv_onchip` | 32 x (4x5 INT32 CSR SpMV, 8 nonzero entries) | 256 product | 1,318 | 423 | 3,420 | 1.65234 | 423 | [20261203_163542_cc5b9f_normalized_sparse_fir](cases/20261203_163542_cc5b9f_normalized_sparse_fir/cw10_spmv_onchip_rocc.sim.log) |
| `cw11_spmm_onchip` | 32 x (3x4 * 4x3 INT32 CSR SpMM, 5 nonzero entries) | 480 MAC | 1,312 | 375 | 3,581 | 0.78125 | 200 | [20261203_163542_cc5b9f_normalized_sparse_fir](cases/20261203_163542_cc5b9f_normalized_sparse_fir/cw11_spmm_onchip_rocc.sim.log) |
| `cw30_fir_lowpass_onchip` | 32 x (16 INT32 FIR samples, 4 taps) | 512 sample | 942 | 624 | 13,664 | 1.21875 | 312 | [20261203_163542_cc5b9f_normalized_sparse_fir](cases/20261203_163542_cc5b9f_normalized_sparse_fir/cw30_fir_lowpass_onchip_rocc.sim.log) |
| `ah02_scaling_onchip` | 15 x (N=64 FP32 scaling) resident batch | 960 item | 1,343 | 1,071 | 30,346 | 1.11563 | 285.6 | [20261203_163659_51b787_normalized_scaling](cases/20261203_163659_51b787_normalized_scaling/ah02_scaling_onchip_rocc.sim.log) |

## 矩阵调用

| 用例 | 规格 | 有效 MAC | 准备拍 | 调用拍 | 恢复拍 | MAC/拍 | 1/MFU | 批次 |
|---|---|---|---|---|---|---|---|---|
| `ah16_gemm_full_64` | 64 cubed INT8 x INT8 -> INT32 GEMM, 3 calls | 786,432 | — | 10,253 | — | 76.7026 | 3.33757 | [20261203_162152_62fdfc_normalized_pilot](cases/20261203_162152_62fdfc_normalized_pilot/ah16_gemm_full_64_rocc.sim.log) |
| `ah16_gemm_full_128` | 128 cubed INT8 x INT8 -> INT32 GEMM, 2 calls | 4,194,304 | — | 25,348 | — | 165.469 | 1.54712 | [20261203_162152_62fdfc_normalized_pilot](cases/20261203_162152_62fdfc_normalized_pilot/ah16_gemm_full_128_rocc.sim.log) |
| `ah24_bp_m32` | M32/K32/N32 BP dX+dW (65536 MAC) | 65,536 | 22,294 | 2,519 | 20,137 | 26.0167 | 9.83984 | [20261203_163246_8c78bf_normalized_supplement](cases/20261203_163246_8c78bf_normalized_supplement/ah24_bp_m32_rocc.sim.log) |
| `ah24_bp_m64` | M64/K64/N64 BP dX+dW (524288 MAC) | 524,288 | 125,980 | 5,666 | 77,752 | 92.5323 | 2.7666 | [20261203_165347_ce8cba_normalized_bp_retry](cases/20261203_165347_ce8cba_normalized_bp_retry/ah24_bp_m64_rocc.sim.log) |
| `ah23_conv_full_64` | N1/C8/OC64/10x10 3x3 valid conv, FP32 dyadic to INT8, INT32 accumulation, FP32 output | 294,912 | 144,630 | 3,525 | 61,843 | 83.663 | 3.0599 | [20261203_163246_8c78bf_normalized_supplement](cases/20261203_163246_8c78bf_normalized_supplement/ah23_conv_full_64_rocc.sim.log) |
| `ah23_conv_full_128` | N1/C16/OC128/10x18 3x3 valid conv, FP32 dyadic to INT8, INT32 accumulation, FP32 output | 2,359,296 | 537,193 | 13,077 | 253,020 | 180.416 | 1.41895 | [20261203_163246_8c78bf_normalized_supplement](cases/20261203_163246_8c78bf_normalized_supplement/ah23_conv_full_128_rocc.sim.log) |
