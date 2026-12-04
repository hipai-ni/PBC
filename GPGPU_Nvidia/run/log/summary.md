# NVIDIA GeForce RTX 5060 Ti 实测汇总

Blackwell（`sm_120`，36 SM / 4608 CUDA Core / 144 TC），Driver 610.88，CUDA 12.9（`nvcc` 12.9.41），`ncu`。全量 79 用例 `smem` + `full` 共 183 条记录：182 通过 / 1 未通过（`ah22_gaussian` full 档 `max_abs_err=4.8e-05`）。逐用例日志见 `cases/`。

## L1 套件（8 例）

| 用例 | 档位 | 实现 | 校验 | 工作量 | 耗时 (ns/项) | 核·拍 | 来源 | 实证 |
|---|---|---|---|---:|---:|---:|---|---|
| l1_simple | smem | cuda_core | PASS | 262144 item | 0.1164 | 8.562 | smem-clk64 | TC_inst=0 |
| l1_simple | full | cuda_core | PASS | 16777216 item | 0.0212 | 210.84 | ncu | TC_inst=0; DRAM=88.6% |
| l1_compute | smem | cuda_core | PASS | 262144 item | 0.1150 | 8.354 | smem-clk64 | TC_inst=0 |
| l1_compute | full | cuda_core | PASS | 16777216 item | 0.0214 | 211.87 | ncu | TC_inst=0; DRAM=87.7% |
| l1_branch1 | smem | cuda_core | PASS | 262144 item | 0.1154 | 8.097 | smem-clk64 | TC_inst=0 |
| l1_branch1 | full | cuda_core | PASS | 16777216 item | 0.0211 | 208.61 | ncu | TC_inst=0; DRAM=88.8% |
| l1_branch2 | smem | cuda_core | PASS | 131072 item | 2.639 | 889.48 | smem-clk64 | TC_inst=0 |
| l1_branch2 | smem | cuda_core_batch | PASS | 262144 item | 0.2308 | 48.141 | smem-clk64 | TC_inst=0 |
| l1_branch2 | full | cuda_core | PASS | 4194304 item | 5.002 | 1767.67 | ncu | TC_inst=0 |
| l1_branch2 | full | cuda_core_batch | PASS | 16777216 item | 0.0335 | 358.36 | ncu | TC_inst=0; DRAM=65.8% |
| l1_mlayer | smem | cuda_core | PASS | 2097152 MAC | 0.0152 | 2.765 | smem-clk64 | TC_inst=0 |
| l1_mlayer | full | cuda_core | PASS | 1073741824 MAC | 0.000226 | 2.861 | ncu | TC_inst=0 |
| l1_branch3 | smem | cuda_core | PASS | 163840 item | 0.3451 | 62.036 | smem-clk64 | TC_inst=0 |
| l1_branch3 | smem | cuda_core_batch | PASS | 163840 item | 0.3483 | 62.031 | smem-clk64 | TC_inst=0 |
| l1_branch3 | full | cuda_core | PASS | 2752512 item | 2.576 | 1342.97 | ncu | TC_inst=0 |
| l1_branch3 | full | cuda_core_batch | PASS | 10125312 item | 0.0320 | 274.15 | ncu | TC_inst=0; DRAM=76.3% |
| l1_dep | smem | cuda_core | PASS | 524288 item | 0.0580 | 4.122 | smem-clk64 | TC_inst=0 |
| l1_dep | smem | cuda_core_batch | PASS | 524288 item | 0.0606 | 4.122 | smem-clk64 | TC_inst=0 |
| l1_dep | full | cuda_core | PASS | 1048576 item | 2.262 | 816.45 | ncu | TC_inst=0 |
| l1_dep | full | cuda_core_batch | PASS | 16777216 item | 0.009826 | 88.200 | ncu | TC_inst=0; DRAM=86.5% |
| l1_indirect | smem | cuda_core | PASS | 262144 item | 0.1053 | 15.282 | smem-clk64 | TC_inst=0 |
| l1_indirect | full | cuda_core | PASS | 16777216 item | 0.2336 | 2879.25 | ncu | TC_inst=0; DRAM=23.4% |

## AIHot FP32 套件（34 例）

| 用例 | 档位 | 实现 | 校验 | 工作量 | 耗时 (ns/项) | 核·拍 | 来源 | 实证 |
|---|---|---|---|---:|---:|---:|---|---|
| ah01_ew_add | smem | cuda_core | PASS | 196608 item | 0.1607 | 12.553 | smem-clk64 | TC_inst=0 |
| ah01_ew_add | full | cuda_core | PASS | 16777216 item | 0.0308 | 325.70 | ncu | TC_inst=0; DRAM=90.8% |
| ah02_scaling | smem | cuda_core | PASS | 262144 item | 0.1165 | 8.564 | smem-clk64 | TC_inst=0 |
| ah02_scaling | full | cuda_core | PASS | 16777216 item | 0.0211 | 208.69 | ncu | TC_inst=0; DRAM=88.5% |
| ah03_ew_silu | smem | cuda_core | PASS | 262144 item | 0.1545 | 19.453 | smem-clk64 | TC_inst=0 |
| ah03_ew_silu | full | cuda_core | PASS | 16777216 item | 0.0211 | 209.15 | ncu | TC_inst=0; DRAM=89% |
| ah04_swiglu | smem | cuda_core | PASS | 196608 item | 0.1901 | 25.499 | smem-clk64 | TC_inst=0 |
| ah04_swiglu | full | cuda_core | PASS | 16777216 item | 0.0306 | 322.16 | ncu | TC_inst=0; DRAM=91% |
| ah05_reduce | smem | cuda_core | PASS | 524288 item | 0.0655 | 11.971 | smem-clk64 | TC_inst=0 |
| ah05_reduce | full | cuda_core | PASS | 16777216 item | 0.009811 | 113.72 | ncu | TC_inst=0; DRAM=95.4% |
| ah06_argmax | smem | cuda_core | PASS | 524288 item | 0.1093 | 21.106 | smem-clk64 | TC_inst=0 |
| ah06_argmax | full | cuda_core | PASS | 16777216 item | 0.0103 | 119.97 | ncu | TC_inst=0; DRAM=89.8% |
| ah07_cumsum | smem | cuda_core | PASS | 131072 item | 0.2568 | 50.146 | smem-clk64 | TC_inst=0 |
| ah07_cumsum | full | cuda_core | PASS | 16777216 item | 0.0496 | 634.56 | ncu | TC_inst=0; DRAM=61.5% |
| ah08_rmsnorm | smem | cuda_core | PASS | 262144 item | 0.1412 | 17.969 | smem-clk64 | TC_inst=0 |
| ah08_rmsnorm | full | cuda_core | PASS | 16777216 item | 0.0211 | 208.05 | ncu | TC_inst=0; DRAM=87.8% |
| ah09_rewards | smem | cuda_core | PASS | 262144 item | 0.1257 | 25.174 | smem-clk64 | TC_inst=0 |
| ah09_rewards | full | cuda_core | PASS | 16777216 item | 0.0212 | 213.37 | ncu | TC_inst=0; DRAM=88.3% |
| ah10_transpose | smem | cuda_core | PASS | 262144 item | 0.1215 | 18.808 | smem-clk64 | TC_inst=0 |
| ah10_transpose | full | cuda_core | PASS | 16777216 item | 0.0234 | 228.42 | ncu | TC_inst=0; DRAM=80.8% |
| ah11_rope | smem | cuda_core | PASS | 196608 item | 0.1276 | 13.364 | smem-clk64 | TC_inst=0 |
| ah11_rope | full | cuda_core | PASS | 16777216 item | 0.0315 | 334.75 | ncu | TC_inst=0; DRAM=88.3% |
| ah12_causal_mask | smem | cuda_core | PASS | 262144 item | 0.1157 | 8.201 | smem-clk64 | TC_inst=0 |
| ah12_causal_mask | full | cuda_core | PASS | 16777216 item | 0.005154 | 35.382 | ncu | TC_inst=0; DRAM=60.3% |
| ah13_gather | smem | cuda_core | PASS | 262144 item | 0.1188 | 9.525 | smem-clk64 | TC_inst=0 |
| ah13_gather | full | cuda_core | PASS | 16777216 item | 0.0213 | 211.10 | ncu | TC_inst=0; DRAM=88.4% |
| ah14_index_add | smem | cuda_core | PASS | 262144 item | 0.2069 | 38.546 | smem-clk64 | TC_inst=0 |
| ah14_index_add | full | cuda_core | PASS | 16777216 item | 0.0160 | 193.44 | ncu | TC_inst=0; DRAM=90.1% |
| ah15_gemv | smem | cuda_core | PASS | 524288 MAC | 0.1364 | 31.441 | smem-clk64 | TC_inst=0 |
| ah15_gemv | full | cublas_fp32 | PASS | 16777216 MAC | 0.0100 | 116.39 | ncu | TC_inst=lib_external; DRAM=93.5% |
| ah15_gemv | full | cuda_core | PASS | 16777216 MAC | 0.009843 | 113.95 | ncu | TC_inst=0; DRAM=95.1% |
| ah16_gemm | smem | cuda_core | PASS | 2097152 MAC | 0 | 12.276 | smem-clk64 | TC_inst=0 |
| ah16_gemm | full | cublas_fp16_tc | PASS | 8589934592 MAC | 0.000042 | 0.5314 | ncu | TC_inst=lib_external; TC=96%; DRAM=12% |
| ah16_gemm | full | cublas_fp32 | PASS | 8589934592 MAC | 0.000122 | 1.554 | ncu | TC_inst=lib_external; DRAM=16% |
| ah16_gemm | full | cublas_tf32 | PASS | 8589934592 MAC | 0.000091 | 1.167 | ncu | TC_inst=lib_external; TC=86.2%; DRAM=12.2% |
| ah16_gemm | full | cuda_core | PASS | 8589934592 MAC | 0.000316 | 4.163 | ncu | TC_inst=0 |
| ah17_maxpool2d | smem | cuda_core | PASS | 262144 item | 0.0652 | 13.193 | smem-clk64 | TC_inst=0 |
| ah17_maxpool2d | full | cuda_core | PASS | 16777216 item | 0.0124 | 122.82 | ncu | TC_inst=0; DRAM=93.5% |
| ah18_safety_softmax | smem | cuda_core | PASS | 262144 item | 0.1197 | 32.697 | smem-clk64 | TC_inst=0 |
| ah18_safety_softmax | full | cuda_core | PASS | 16777216 item | 0.0216 | 234.47 | ncu | TC_inst=0; DRAM=81.5% |
| ah19_online_softmax | smem | cuda_core | PASS | 262144 item | 0.2201 | 67.353 | smem-clk64 | TC_inst=0 |
| ah19_online_softmax | full | cuda_core | PASS | 16777216 item | 0.0219 | 232.49 | ncu | TC_inst=0; DRAM=81.4% |
| ah20_topk | smem | cuda_core | PASS | 524288 item | 0.1810 | 58.925 | smem-clk64 | TC_inst=0 |
| ah20_topk | full | cuda_core | PASS | 16777216 item | 0.1140 | 1441.65 | ncu | TC_inst=0 |
| ah21_turboquant | smem | cuda_core | PASS | 524288 item | 0.0885 | 25.665 | smem-clk64 | TC_inst=0 |
| ah21_turboquant | full | cuda_core | PASS | 16777216 item | 0.0217 | 245.74 | ncu | TC_inst=0; DRAM=78.9% |
| ah22_gaussian | smem | cuda_core | PASS | 262144 item | 0.1512 | 45.131 | smem-clk64 | TC_inst=0 |
| ah22_gaussian | full | cuda_core | FAIL(4.8e-5) | 16777216 item | 0.009819 | 85.862 | ncu | TC_inst=0; DRAM=87.2% |
| ah23_convolution | smem | cuda_core | PASS | 9437184 MAC | 0.0281 | 9.114 | smem-clk64 | TC_inst=0 |
| ah23_convolution | full | cublas_fp16_tc | PASS | 9663676416 MAC | 0.000116 | 1.487 | ncu | TC_inst=lib_external; TC=33.9%; DRAM=31.6% |
| ah23_convolution | full | cublas_fp32 | PASS | 9663676416 MAC | 0.000279 | 3.580 | ncu | TC_inst=lib_external; DRAM=25.4% |
| ah23_convolution | full | cuda_core | PASS | 9663676416 MAC | 0.001323 | 16.962 | ncu | TC_inst=0 |
| ah24_bp | smem | cuda_core | PASS | 4194304 MAC | 0.0399 | 12.263 | smem-clk64 | TC_inst=0 |
| ah24_bp | full | cublas_fp16_tc | PASS | 17179869184 MAC | 0.000041 | 0.5274 | ncu | TC_inst=lib_external; TC=95.6%; DRAM=12.2% |
| ah24_bp | full | cublas_fp32 | PASS | 17179869184 MAC | 0.000129 | 1.650 | ncu | TC_inst=lib_external; DRAM=14.1% |
| ah24_bp | full | cuda_core | PASS | 17179869184 MAC | 0.001194 | 15.502 | ncu | TC_inst=0 |
| ah25_flash_attn | smem | cuda_core | PASS | 8388608 product | 0.0422 | 13.842 | smem-clk64 | TC_inst=64 |
| ah25_flash_attn | full | cublas_fp16_tc | PASS | 17179869184 product | 0.000128 | 1.605 | ncu | TC_inst=lib_external; TC=31.5%; DRAM=15.3% |
| ah25_flash_attn | full | cublas_fp32 | PASS | 17179869184 product | 0.000341 | 4.256 | ncu | TC_inst=lib_external; DRAM=48.4% |
| ah25_flash_attn | full | cuda_core | PASS | 17179869184 product | 0.006139 | 79.252 | ncu | TC_inst=64 |
| ah26_kvcache_attn | smem | cuda_core | PASS | 65536 product | 0.1497 | 1086.25 | ncu | TC_inst=0 |
| ah26_kvcache_attn | full | cublas_fp16_tc | PASS | 134217728 product | 0.001399 | 15.660 | ncu | TC_inst=lib_external; TC=19.9%; DRAM=90.9% |
| ah26_kvcache_attn | full | cublas_fp32 | PASS | 134217728 product | 0.002614 | 30.031 | ncu | TC_inst=lib_external; DRAM=93.2% |
| ah26_kvcache_attn | full | cuda_core | PASS | 134217728 product | 0.005723 | 73.564 | ncu | TC_inst=0; DRAM=37.2% |
| ah27_mha_prefill | smem | cuda_core | PASS | 2375680 product | 0.0488 | 16.269 | smem-clk64 | TC_inst=0 |
| ah27_mha_prefill | full | cublas_fp16_tc | PASS | 9127854080 product | 0.000066 | 0.8875 | ncu | TC_inst=lib_external; TC=60.9%; DRAM=38.1% |
| ah27_mha_prefill | full | cublas_fp32 | PASS | 9127854080 product | 0.000171 | 2.139 | ncu | TC_inst=lib_external; DRAM=19.2% |
| ah27_mha_prefill | full | cuda_core | PASS | 9127854080 product | 0.001254 | 16.202 | ncu | TC_inst=0 |
| ah28_mla | smem | cuda_core | PASS | 2527744 product | 0.0670 | 22.675 | smem-clk64 | TC_inst=0 |
| ah28_mla | full | cublas_fp16_tc | PASS | 5844570112 product | 0.000084 | 1.135 | ncu | TC_inst=lib_external; TC=50.4%; DRAM=45.5% |
| ah28_mla | full | cublas_fp32 | PASS | 5844570112 product | 0.000210 | 2.632 | ncu | TC_inst=lib_external; DRAM=22.3% |
| ah28_mla | full | cuda_core | PASS | 5844570112 product | 0.000709 | 9.625 | ncu | TC_inst=0 |
| ah29_mhc | smem | cuda_core | PASS | 262144 item | 3.091 | 1104.45 | smem-clk64 | TC_inst=0 |
| ah29_mhc | full | cuda_core | PASS | 16777216 item | 0.1286 | 1657.74 | ncu | TC_inst=0; DRAM=11.8% |
| ah30_engram | smem | cuda_core | PASS | 262144 item | 0.1454 | 40.689 | smem-clk64 | TC_inst=0 |
| ah30_engram | full | cuda_core | PASS | 16777216 item | 0.0296 | 319.58 | ncu | TC_inst=0; DRAM=89.1% |
| ah31_block_scale | smem | cuda_core | PASS | 524288 item | 0.0482 | 12.595 | smem-clk64 | TC_inst=0 |
| ah31_block_scale | full | cuda_core | PASS | 16777216 item | 0.0287 | 366.01 | ncu | TC_inst=0; DRAM=55.6% |
| ah32_kv_page | smem | cuda_core | PASS | 262144 item | 0.0805 | 17.813 | smem-clk64 | TC_inst=0 |
| ah32_kv_page | full | cuda_core | PASS | 16777216 item | 0.0446 | 490.34 | ncu | TC_inst=0; DRAM=82.4% |
| ah33_mha_decode | smem | cuda_core | PASS | 81920 product | 0.6021 | 1623.75 | ncu | TC_inst=0 |
| ah33_mha_decode | full | cublas_fp16_tc | PASS | 1207959552 product | 0.000652 | 7.584 | ncu | TC_inst=lib_external; TC=17.9%; DRAM=91.5% |
| ah33_mha_decode | full | cublas_fp32 | PASS | 1207959552 product | 0.001285 | 15.326 | ncu | TC_inst=lib_external; DRAM=91.7% |
| ah33_mha_decode | full | cuda_core | PASS | 1207959552 product | 0.002428 | 30.253 | ncu | TC_inst=0; DRAM=45.2% |
| ah34_mla_decode | full | cublas_fp16_tc | PASS | 1217208320 product | 0.000317 | 3.144 | ncu | TC_inst=lib_external; TC=24%; DRAM=75.9% |
| ah34_mla_decode | full | cublas_fp32 | PASS | 1217208320 product | 0.000698 | 8.470 | ncu | TC_inst=lib_external; DRAM=54.7% |
| ah34_mla_decode | full | cuda_core | PASS | 1217208320 product | 0.005422 | 70.440 | ncu | TC_inst=0 |

## Case World 套件（37 例）

| 用例 | 档位 | 实现 | 校验 | 工作量 | 耗时 (ns/项) | 核·拍 | 来源 | 实证 |
|---|---|---|---|---:|---:|---:|---|---|
| cw01_narcissus | smem | cuda_core | PASS | 3686400 candidate | 0.0446 | 15.387 | smem-clk64 | TC_inst=0 |
| cw01_narcissus | full | cuda_core | PASS | 58982400 candidate | 0.000912 | 10.915 | ncu | TC_inst=0 |
| cw02_times_table | smem | cuda_core | PASS | 737280 item | 0.0395 | 8.398 | smem-clk64 | TC_inst=0 |
| cw02_times_table | full | cuda_core | PASS | 2949120 item | 0.0300 | 383.06 | ncu | TC_inst=0; DRAM=12.7% |
| cw03_relu | smem | cuda_core | PASS | 262144 item | 0.1180 | 8.947 | smem-clk64 | TC_inst=0 |
| cw03_relu | full | cuda_core | PASS | 8388608 item | 0.0213 | 167.29 | ncu | TC_inst=0; DRAM=91.2% |
| cw04_clip0_1 | smem | cuda_core | PASS | 262144 item | 0.1050 | 9.578 | smem-clk64 | TC_inst=0 |
| cw04_clip0_1 | full | cuda_core | PASS | 8388608 item | 0.0211 | 167.27 | ncu | TC_inst=0; DRAM=90.8% |
| cw05_topk | smem | cuda_core | PASS | 524288 item | 0.2254 | 71.798 | smem-clk64 | TC_inst=0 |
| cw05_topk | full | cuda_core | PASS | 4194304 item | 0.0776 | 978.18 | ncu | TC_inst=0; DRAM=11.1% |
| cw06_bfs | smem | cuda_core | PASS | 262144 node | 1.940 | 683.57 | smem-clk64 | TC_inst=0 |
| cw06_bfs | full | cuda_core | PASS | 2097152 node | 0.0745 | 917.07 | ncu | TC_inst=0; DRAM=11.4% |
| cw07_dfs | smem | cuda_core | PASS | 262144 node | 3.064 | 1089.94 | smem-clk64 | TC_inst=0 |
| cw07_dfs | full | cuda_core | PASS | 2097152 node | 0.0819 | 1000.08 | ncu | TC_inst=0; DRAM=35.9% |
| cw08_binsearch | smem | cuda_core | PASS | 262144 query | 1.529 | 537.98 | smem-clk64 | TC_inst=0 |
| cw08_binsearch | full | cuda_core | PASS | 2097152 query | 0.1433 | 1887.70 | ncu | TC_inst=0 |
| cw09_cordic | smem | cuda_core | PASS | 131072 angle | 1.490 | 515.87 | smem-clk64 | TC_inst=0 |
| cw09_cordic | full | cuda_core | PASS | 4194304 angle | 0.0487 | 542.01 | ncu | TC_inst=0; DRAM=61.8% |
| cw10_spmv | smem | cuda_core | PASS | 491520 nnz | 0.4078 | 141.17 | smem-clk64 | TC_inst=0 |
| cw10_spmv | full | cuda_core | PASS | 3932160 nnz | 0.0311 | 395.74 | ncu | TC_inst=0; DRAM=58% |
| cw11_spmm | smem | cuda_core | PASS | 2097152 MAC | 0.0885 | 29.883 | smem-clk64 | TC_inst=0 |
| cw11_spmm | full | cuda_core | PASS | 16777216 MAC | 0.002600 | 32.706 | ncu | TC_inst=0; DRAM=15.1% |
| cw12_stencil | smem | cuda_core | PASS | 524288 cell | 0.1497 | 48.886 | smem-clk64 | TC_inst=0 |
| cw12_stencil | full | cuda_core | PASS | 16777216 cell | 0.0224 | 247.43 | ncu | TC_inst=0; DRAM=80.3% |
| cw13_dgeev | smem | cuda_core | PASS | 4096 matrix | 17.121 | 3944.16 | smem-clk64 | TC_inst=0 |
| cw13_dgeev | full | cuda_core | PASS | 65536 matrix | 1.520 | 18033.19 | ncu | TC_inst=0 |
| cw14_lin_interp | smem | cuda_core | PASS | 16777216 knot | 0.0155 | 5.028 | smem-clk64 | TC_inst=0 |
| cw14_lin_interp | full | cuda_core | PASS | 4194304 knot | 0.004051 | 42.632 | ncu | TC_inst=0 |
| cw15_lagrange | smem | cuda_core | PASS | 14680064 factor | 0.007945 | 2.246 | smem-clk64 | TC_inst=0 |
| cw15_lagrange | full | cuda_core | PASS | 8650752 factor | 0.003879 | 41.662 | ncu | TC_inst=0 |
| cw16_lsq_linear | smem | cuda_core | PASS | 262144 pair | 0.0876 | 17.846 | smem-clk64 | TC_inst=0 |
| cw16_lsq_linear | full | cuda_core | PASS | 4194304 pair | 0.0252 | 311.58 | ncu | TC_inst=0; DRAM=70.1% |
| cw17_solve3 | smem | cuda_core | PASS | 32768 system | 1.594 | 493.40 | smem-clk64 | TC_inst=0 |
| cw17_solve3 | full | cuda_core | PASS | 65536 system | 0.2295 | 2358.00 | ncu | TC_inst=0; DRAM=54.5% |
| cw18_warp_affine | smem | cuda_core | PASS | 524288 pixel | 0.1264 | 40.305 | smem-clk64 | TC_inst=0 |
| cw18_warp_affine | full | cuda_core | PASS | 16777216 pixel | 0.0256 | 275.82 | ncu | TC_inst=0; DRAM=65.5% |
| cw19_maxpool1d | smem | cuda_core | PASS | 262016 window | 0.1513 | 27.285 | smem-clk64 | TC_inst=0 |
| cw19_maxpool1d | full | cuda_core | PASS | 8388607 window | 0.0321 | 316.63 | ncu | TC_inst=0; DRAM=88.6% |
| cw20_maxpool2d | smem | cuda_core | PASS | 131072 window | 0.1466 | 33.243 | smem-clk64 | TC_inst=0 |
| cw20_maxpool2d | full | cuda_core | PASS | 4194304 window | 0.0494 | 493.76 | ncu | TC_inst=0; DRAM=93.5% |
| cw21_l2dist | smem | cuda_core | PASS | 524288 pair | 0.0754 | 19.426 | smem-clk64 | TC_inst=0 |
| cw21_l2dist | full | cuda_core | PASS | 16777216 pair | 0.0229 | 285.74 | ncu | TC_inst=0; DRAM=76.2% |
| cw23_search_topk | smem | cuda_core | PASS | 524288 candidate | 0.2123 | 69.301 | smem-clk64 | TC_inst=0 |
| cw23_search_topk | full | cuda_core | PASS | 4194304 candidate | 0.0764 | 974.56 | ncu | TC_inst=0; DRAM=11.2% |
| cw24_batchnorm | smem | cuda_core | PASS | 524288 item | 0.0364 | 8.169 | smem-clk64 | TC_inst=0 |
| cw24_batchnorm | full | cuda_core | PASS | 16777216 item | 0.0211 | 213.07 | ncu | TC_inst=0; DRAM=88.8% |
| cw25_rle_enc | smem | cuda_core | PASS | 196608 item | 0.7843 | 246.65 | smem-clk64 | TC_inst=0 |
| cw25_rle_enc | full | cuda_core | PASS | 8388608 item | 0.0547 | 469.43 | ncu | TC_inst=0; DRAM=28.4% |
| cw26_rle_dec | smem | cuda_core | PASS | 389184 out_item | 0.2417 | 62.032 | smem-clk64 | TC_inst=0 |
| cw26_rle_dec | full | cuda_core | PASS | 8271984 out_item | 0.0624 | 631.49 | ncu | TC_inst=0; DRAM=27.9% |
| cw27_rle2d_enc | smem | cuda_core | PASS | 196608 pixel | 0.5492 | 122.18 | smem-clk64 | TC_inst=0 |
| cw27_rle2d_enc | full | cuda_core | PASS | 8388608 pixel | 0.0548 | 611.02 | ncu | TC_inst=0; DRAM=26.3% |
| cw28_rs_enc | smem | cuda_core | PASS | 491520 symbol | 0.9242 | 320.68 | smem-clk64 | TC_inst=0 |
| cw28_rs_enc | full | cuda_core | PASS | 983040 symbol | 0.0861 | 1043.94 | ncu | TC_inst=0 |
| cw29_rs_dec | smem | cuda_core | PASS | 491520 symbol | 0.7190 | 237.70 | smem-clk64 | TC_inst=0 |
| cw29_rs_dec | full | cuda_core | PASS | 983040 symbol | 0.0928 | 1136.76 | ncu | TC_inst=0 |
| cw30_fir | smem | cuda_core | PASS | 262144 sample | 0.2921 | 69.998 | smem-clk64 | TC_inst=0 |
| cw30_fir | full | cuda_core | PASS | 4194304 sample | 0.0305 | 393.31 | ncu | TC_inst=0; DRAM=32.5% |
| cw31_kalman | smem | cuda_core | PASS | 196608 sample | 0.1964 | 40.477 | smem-clk64 | TC_inst=0 |
| cw31_kalman | full | cuda_core | PASS | 4194304 sample | 0.1232 | 1371.53 | ncu | TC_inst=0; DRAM=38.5% |
| cw32_huff_enc | smem | cuda_core | PASS | 16384 symbol | 36.341 | 12548.10 | smem-clk64 | TC_inst=0 |
| cw32_huff_enc | full | cuda_core | PASS | 1048576 symbol | 0.6485 | 8412.75 | ncu | TC_inst=0 |
| cw33_huff_dec | smem | cuda_core | PASS | 1048576 symbol | 1.576 | 553.52 | smem-clk64 | TC_inst=0 |
| cw33_huff_dec | full | cuda_core | PASS | 4194304 symbol | 0.0781 | 993.66 | ncu | TC_inst=0 |
| cw34_pkt_proc | smem | cuda_core | PASS | 32768 packet | 5.480 | 1524.89 | smem-clk64 | TC_inst=0 |
| cw34_pkt_proc | full | cuda_core | PASS | 1048576 packet | 0.1692 | 1519.17 | ncu | TC_inst=0; DRAM=81.9% |
| cw35_bpc | smem | cuda_core | PASS | 196608 word | 0.5308 | 138.51 | smem-clk64 | TC_inst=0 |
| cw35_bpc | full | cuda_core | PASS | 4194304 word | 0.0749 | 936.70 | ncu | TC_inst=0; DRAM=46.9% |
| cw36_matadd | smem | cuda_core | PASS | 229376 item | 0.1213 | 12.625 | smem-clk64 | TC_inst=0 |
| cw36_matadd | full | cuda_core | PASS | 16777216 item | 0.0307 | 328.27 | ncu | TC_inst=0; DRAM=90.9% |
| cw37_knn | smem | cuda_core | PASS | 131072 point | 0.2548 | 45.792 | smem-clk64 | TC_inst=0 |
| cw37_knn | full | cuda_core | PASS | 4194304 point | 0.3931 | 4975.33 | ncu | TC_inst=0 |
| cw38_gauss_elim | smem | cuda_core | PASS | 16384 system | 5.707 | 1489.16 | smem-clk64 | TC_inst=0 |
| cw38_gauss_elim | full | cuda_core | PASS | 65536 system | 0.2593 | 2984.13 | ncu | TC_inst=0; DRAM=72.1% |

