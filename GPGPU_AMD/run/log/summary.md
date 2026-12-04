# AMD Radeon RX 9060 XT 实测汇总

RDNA 4（`gfx1200`，16 WGP / 32 CU / 2048 SP / 64 AI-WMMA），ROCm 7.14.0（`clang++ -x hip`）。全量 79 用例 `smem` + `full` 共 182 条记录：182/182 通过。`full` 档核·拍为事件耗时乘以核后采频估算（`*` 表示采频低于 2000 MHz）。逐用例日志见 `cases/`。

## L1 套件（8 例）

| 用例 | 档位 | 实现 | 校验 | 工作量 | 耗时 (ns/项) | 核·拍 | 来源 | 实证 |
|---|---|---|---|---:|---:|---:|---|---|
| l1_simple | smem | hip_core | PASS | 262144 item | 0.0488 | 8.151 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=164GB/s |
| l1_simple | full | hip_core | PASS | 16777216 item | 0.0283 | 70.026* | hw-sclk(估算) | ISA_WMMA=0; live=1207MHz; BW=282GB/s |
| l1_compute | smem | hip_core | PASS | 262144 item | 0.0484 | 8.152 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=165GB/s |
| l1_compute | full | hip_core | PASS | 16777216 item | 0.0283 | 162.77 | hw-sclk(估算) | ISA_WMMA=0; live=2806MHz; BW=282GB/s |
| l1_branch1 | smem | hip_core | PASS | 262144 item | 0.003242 | 8.427 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=2467GB/s; 0.62TF/s |
| l1_branch1 | full | hip_core | PASS | 16777216 item | 0.0284 | 163.34 | hw-sclk(估算) | ISA_WMMA=0; live=2806MHz; BW=281GB/s |
| l1_branch2 | smem | hip_core | PASS | 131072 item | 3.747 | 1217.18 | smem-clk64 | ISA_WMMA=0; prop=2740MHz |
| l1_branch2 | smem | hip_core_batch | PASS | 262144 item | 0.1940 | 32.260 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=46GB/s |
| l1_branch2 | full | hip_core | PASS | 4194304 item | 5.029 | 1982.35 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz |
| l1_branch2 | full | hip_core_batch | PASS | 16777216 item | 0.0455 | 286.76 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz; BW=208GB/s |
| l1_mlayer | smem | hip_core | PASS | 2097152 MAC | 0.0261 | 5.651 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=14GB/s |
| l1_mlayer | full | hip_core | PASS | 1073741824 MAC | 0.000783 | 4.972 | hw-sclk(估算) | ISA_WMMA=0; live=3100MHz; BW=15GB/s; 2.55TF/s |
| l1_branch3 | smem | hip_core | PASS | 163840 item | 0.7629 | 82.615 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=10GB/s |
| l1_branch3 | smem | hip_core_batch | PASS | 163840 item | 0.7733 | 82.615 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=10GB/s |
| l1_branch3 | full | hip_core | PASS | 2752512 item | 3.673 | 1476.59 | hw-sclk(估算) | ISA_WMMA=0; live=3141MHz |
| l1_branch3 | full | hip_core_batch | PASS | 10125312 item | 0.0478 | 278.08 | hw-sclk(估算) | ISA_WMMA=0; live=2840MHz; BW=167GB/s |
| l1_dep | smem | hip_core | PASS | 524288 item | 0.0116 | 4.942 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=344GB/s |
| l1_dep | smem | hip_core_batch | PASS | 524288 item | 0.0605 | 4.870 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=66GB/s |
| l1_dep | full | hip_core | PASS | 1048576 item | 5.954 | 2346.83 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz |
| l1_dep | full | hip_core_batch | PASS | 16777216 item | 0.0409 | 257.91 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz; BW=98GB/s |
| l1_indirect | smem | hip_core | PASS | 262144 item | 0.0622 | 12.421 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=177GB/s |
| l1_indirect | full | hip_core | PASS | 16777216 item | 0.7267 | 4612.68 | hw-sclk(估算) | ISA_WMMA=0; live=3100MHz; BW=15GB/s |

## AIHot FP32 套件（34 例）

| 用例 | 档位 | 实现 | 校验 | 工作量 | 耗时 (ns/项) | 核·拍 | 来源 | 实证 |
|---|---|---|---|---:|---:|---:|---|---|
| ah01_ew_add | smem | hip_core | PASS | 196608 item | 0.1579 | 12.285 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=76GB/s |
| ah01_ew_add | full | hip_core | PASS | 16777216 item | 0.0401 | 254.79 | hw-sclk(估算) | ISA_WMMA=0; live=3100MHz; BW=299GB/s |
| ah02_scaling | smem | hip_core | PASS | 262144 item | 0.0668 | 8.146 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=120GB/s |
| ah02_scaling | full | hip_core | PASS | 16777216 item | 0.0281 | 165.35 | hw-sclk(估算) | ISA_WMMA=0; live=2874MHz; BW=285GB/s |
| ah03_ew_silu | smem | hip_core | PASS | 262144 item | 0.1942 | 25.511 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=41GB/s |
| ah03_ew_silu | full | hip_core | PASS | 16777216 item | 0.0282 | 164.26 | hw-sclk(估算) | ISA_WMMA=0; live=2840MHz; BW=283GB/s; 0.14TF/s |
| ah04_swiglu | smem | hip_core | PASS | 196608 item | 0.1541 | 28.598 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=78GB/s |
| ah04_swiglu | full | hip_core | PASS | 16777216 item | 0.0403 | 234.15 | hw-sclk(估算) | ISA_WMMA=0; live=2840MHz; BW=298GB/s; 0.12TF/s |
| ah05_reduce | smem | hip_core | PASS | 524288 item | 0.0927 | 13.428 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=43GB/s |
| ah05_reduce | full | hip_core | PASS | 16777216 item | 0.0137 | 34.032* | hw-sclk(估算) | ISA_WMMA=0; live=1210MHz; BW=291GB/s |
| ah06_argmax | smem | hip_core | PASS | 524288 item | 0.1770 | 36.457 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=23GB/s |
| ah06_argmax | full | hip_core | PASS | 16777216 item | 0.0142 | 80.136 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=282GB/s |
| ah07_cumsum | smem | hip_core | PASS | 131072 item | 0.4211 | 65.369 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=19GB/s |
| ah07_cumsum | full | hip_core | PASS | 16777216 item | 0.0549 | 346.00 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz; BW=292GB/s |
| ah08_rmsnorm | smem | hip_core | PASS | 262144 item | 0.1961 | 22.845 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=41GB/s |
| ah08_rmsnorm | full | hip_core | PASS | 16777216 item | 0.0287 | 164.23 | hw-sclk(估算) | ISA_WMMA=0; live=2790MHz; BW=278GB/s; 0.14TF/s |
| ah09_rewards | smem | hip_core | PASS | 262144 item | 0.1938 | 33.660 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=41GB/s |
| ah09_rewards | full | hip_core | PASS | 16777216 item | 0.0279 | 169.27 | hw-sclk(估算) | ISA_WMMA=0; live=2964MHz; BW=287GB/s; 0.22TF/s |
| ah10_transpose | smem | hip_core | PASS | 262144 item | 0.1797 | 16.906 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=45GB/s |
| ah10_transpose | full | hip_core | PASS | 16777216 item | 0.0406 | 254.28 | hw-sclk(估算) | ISA_WMMA=0; live=3060MHz; BW=197GB/s |
| ah11_rope | smem | hip_core | PASS | 196608 item | 0.1587 | 12.173 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=76GB/s |
| ah11_rope | full | hip_core | PASS | 16777216 item | 0.0403 | 233.07 | hw-sclk(估算) | ISA_WMMA=0; live=2823MHz; BW=298GB/s |
| ah12_causal_mask | smem | hip_core | PASS | 262144 item | 0.0582 | 11.263 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=34GB/s |
| ah12_causal_mask | full | hip_core | PASS | 16777216 item | 0.006473 | 36.551 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=309GB/s |
| ah13_gather | smem | hip_core | PASS | 262144 item | 0.1219 | 9.200 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=67GB/s |
| ah13_gather | full | hip_core | PASS | 16777216 item | 0.0289 | 175.17 | hw-sclk(估算) | ISA_WMMA=0; live=2964MHz; BW=277GB/s |
| ah14_index_add | smem | hip_core | PASS | 262144 item | 1.273 | 392.22 | smem-clk64 | ISA_WMMA=0; prop=2740MHz |
| ah14_index_add | full | hip_core | PASS | 16777216 item | 0.2713 | 1733.34 | hw-sclk(估算) | ISA_WMMA=0; live=3120MHz; BW=44GB/s |
| ah15_gemv | smem | hip_core | PASS | 524288 MAC | 0.3631 | 45.814 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=11GB/s |
| ah15_gemv | full | hip_core | PASS | 16777216 MAC | 0.0140 | 78.873 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=287GB/s; 0.14TF/s |
| ah15_gemv | full | hipblas_fp32 | PASS | 16777216 MAC | 0.0175 | 43.218* | hw-sclk(估算) | ISA_WMMA=lib_external; live=1207MHz; BW=229GB/s; 0.11TF/s |
| ah16_gemm | smem | hip_core | PASS | 2097152 MAC | 0 | 35.227 | smem-clk64 | ISA_WMMA=0; prop=2740MHz |
| ah16_gemm | full | hip_core | PASS | 8589934592 MAC | 0.000443 | 2.813 | hw-sclk(估算) | ISA_WMMA=0; live=3100MHz; BW=13GB/s; 4.51TF/s |
| ah16_gemm | full | hipblas_fp16_wmma | PASS | 8589934592 MAC | 0.000034 | 0.1906 | hw-sclk(估算) | ISA_WMMA=lib_external; live=2773MHz; BW=116GB/s; 59.61TF/s |
| ah16_gemm | full | hipblas_fp32 | PASS | 8589934592 MAC | 0.000256 | 1.595 | hw-sclk(估算) | ISA_WMMA=lib_external; live=3040MHz; BW=23GB/s; 7.81TF/s |
| ah17_maxpool2d | smem | hip_core | PASS | 262144 item | 0.0652 | 13.117 | smem-clk64 | ISA_WMMA=0; live=2741MHz; BW=77GB/s |
| ah17_maxpool2d | full | hip_core | PASS | 16777216 item | 0.0175 | 98.764 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=286GB/s |
| ah18_safety_softmax | smem | hip_core | PASS | 262144 item | 0.2096 | 34.914 | smem-clk64 | ISA_WMMA=0; live=2741MHz; BW=38GB/s |
| ah18_safety_softmax | full | hip_core | PASS | 16777216 item | 0.0300 | 170.67 | hw-sclk(估算) | ISA_WMMA=0; live=2773MHz; BW=266GB/s; 0.17TF/s |
| ah19_online_softmax | smem | hip_core | PASS | 262144 item | 0.1945 | 47.188 | smem-clk64 | ISA_WMMA=0; live=2741MHz; BW=41GB/s |
| ah19_online_softmax | full | hip_core | PASS | 16777216 item | 0.0289 | 164.29 | hw-sclk(估算) | ISA_WMMA=0; live=2773MHz; BW=277GB/s; 0.21TF/s |
| ah20_topk | smem | hip_core | PASS | 524288 item | 0.2126 | 50.658 | smem-clk64 | ISA_WMMA=0; live=2741MHz; BW=38GB/s |
| ah20_topk | full | hip_core | PASS | 16777216 item | 0.1032 | 650.76 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz; BW=39GB/s |
| ah21_turboquant | smem | hip_core | PASS | 524288 item | 0.0941 | 17.914 | smem-clk64 | ISA_WMMA=0; live=2741MHz; BW=85GB/s |
| ah21_turboquant | full | hip_core | PASS | 16777216 item | 0.0289 | 164.31 | hw-sclk(估算) | ISA_WMMA=0; live=2773MHz; BW=277GB/s |
| ah22_gaussian | smem | hip_core | PASS | 262144 item | 0.3418 | 72.864 | smem-clk64 | ISA_WMMA=0; live=2741MHz; BW=12GB/s |
| ah22_gaussian | full | hip_core | PASS | 16777216 item | 0.0148 | 83.569 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=270GB/s; 0.54TF/s |
| ah23_convolution | smem | hip_core | PASS | 9437184 MAC | 0.0376 | 5.156 | smem-clk64 | ISA_WMMA=0; prop=2740MHz |
| ah23_convolution | full | hip_core | PASS | 9663676416 MAC | 0.000876 | 5.522 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz; 2.28TF/s |
| ah23_convolution | full | hipblas_fp16_wmma | PASS | 9663676416 MAC | 0.000163 | 1.017 | hw-sclk(估算) | ISA_WMMA=lib_external; live=3040MHz; BW=24GB/s; 12.24TF/s |
| ah23_convolution | full | hipblas_fp32 | PASS | 9663676416 MAC | 0.000376 | 2.373 | hw-sclk(估算) | ISA_WMMA=lib_external; live=3079MHz; BW=10GB/s; 5.32TF/s |
| ah24_bp | smem | hip_core | PASS | 4194304 MAC | 0.2351 | 82.813 | smem-clk64 | ISA_WMMA=0; prop=2740MHz |
| ah24_bp | full | hip_core | PASS | 17179869184 MAC | 0.001422 | 9.029 | hw-sclk(估算) | ISA_WMMA=0; live=3100MHz; 1.41TF/s |
| ah24_bp | full | hipblas_fp16_wmma | PASS | 17179869184 MAC | 0.000032 | 0.1812 | hw-sclk(估算) | ISA_WMMA=lib_external; live=2773MHz; BW=153GB/s; 62.70TF/s |
| ah24_bp | full | hipblas_fp32 | PASS | 17179869184 MAC | 0.000245 | 1.538 | hw-sclk(估算) | ISA_WMMA=lib_external; live=3060MHz; BW=20GB/s; 8.15TF/s |
| ah25_flash_attn | smem | hip_core | PASS | 8388608 product | 0.0377 | 11.514 | smem-clk64 | ISA_WMMA=0; prop=2740MHz |
| ah25_flash_attn | full | hip_core | PASS | 17179869184 product | 0.0107 | 73.420 | hw-sclk(估算) | ISA_WMMA=0; live=3340MHz; 0.19TF/s |
| ah25_flash_attn | full | hipblas_fp16_wmma | PASS | 17179869184 product | 0.000264 | 1.685 | hw-sclk(估算) | ISA_WMMA=lib_external; live=3120MHz; BW=30GB/s; 7.58TF/s |
| ah25_flash_attn | full | hipblas_fp32 | PASS | 17179869184 product | 0.000381 | 2.401 | hw-sclk(估算) | ISA_WMMA=lib_external; live=3079MHz; BW=41GB/s; 5.25TF/s |
| ah26_kvcache_attn | smem | hip_core | PASS | 65536 product | 0.4669 | 1153.89 | hw-sclk(估算) | ISA_WMMA=0; live=1207MHz |
| ah26_kvcache_attn | full | hip_core | PASS | 134217728 product | 0.0168 | 106.45 | hw-sclk(估算) | ISA_WMMA=0; live=3100MHz; BW=60GB/s; 0.12TF/s |
| ah26_kvcache_attn | full | hipblas_fp16_wmma | PASS | 134217728 product | 0.002196 | 12.470 | hw-sclk(估算) | ISA_WMMA=lib_external; live=2773MHz; BW=230GB/s; 0.91TF/s |
| ah26_kvcache_attn | full | hipblas_fp32 | PASS | 134217728 product | 0.005399 | 30.486 | hw-sclk(估算) | ISA_WMMA=lib_external; live=2757MHz; BW=187GB/s; 0.37TF/s |
| ah27_mha_prefill | smem | hip_core | PASS | 2375680 product | 0.1289 | 39.433 | smem-clk64 | ISA_WMMA=0; live=2773MHz |
| ah27_mha_prefill | full | hip_core | PASS | 9127854080 product | 0.001999 | 12.689 | hw-sclk(估算) | ISA_WMMA=0; live=3100MHz; 1.00TF/s |
| ah27_mha_prefill | full | hipblas_fp16_wmma | PASS | 9127854080 product | 0.000087 | 0.4966 | hw-sclk(估算) | ISA_WMMA=lib_external; live=2790MHz; BW=106GB/s; 23.01TF/s |
| ah27_mha_prefill | full | hipblas_fp32 | PASS | 9127854080 product | 0.000350 | 2.153 | hw-sclk(估算) | ISA_WMMA=lib_external; live=3001MHz; BW=26GB/s; 5.71TF/s |
| ah28_mla | smem | hip_core | PASS | 2527744 product | 0.1357 | 41.805 | smem-clk64 | ISA_WMMA=0; live=2757MHz |
| ah28_mla | full | hip_core | PASS | 5844570112 product | 0.001222 | 7.757 | hw-sclk(估算) | ISA_WMMA=0; live=3100MHz; 1.64TF/s |
| ah28_mla | full | hipblas_fp16_wmma | PASS | 5844570112 product | 0.000148 | 0.8390 | hw-sclk(估算) | ISA_WMMA=lib_external; live=2773MHz; BW=56GB/s; 13.54TF/s |
| ah28_mla | full | hipblas_fp32 | PASS | 5844570112 product | 0.000427 | 2.692 | hw-sclk(估算) | ISA_WMMA=lib_external; live=3079MHz; BW=20GB/s; 4.69TF/s |
| ah29_mhc | smem | hip_core | PASS | 262144 item | 3.172 | 1202.44 | smem-clk64 | ISA_WMMA=0; live=3141MHz |
| ah29_mhc | full | hip_core | PASS | 16777216 item | 0.2154 | 1385.75 | hw-sclk(估算) | ISA_WMMA=0; live=3141MHz; BW=37GB/s |
| ah30_engram | smem | hip_core | PASS | 262144 item | 0.4539 | 45.019 | smem-clk64 | ISA_WMMA=0; live=1207MHz; BW=27GB/s |
| ah30_engram | full | hip_core | PASS | 16777216 item | 0.0311 | 175.60 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=386GB/s |
| ah31_block_scale | smem | hip_core | PASS | 524288 item | 0.0361 | 8.352 | smem-clk64 | ISA_WMMA=0; live=2741MHz; BW=228GB/s |
| ah31_block_scale | full | hip_core | PASS | 16777216 item | 0.0671 | 420.55 | hw-sclk(估算) | ISA_WMMA=0; live=3060MHz; BW=123GB/s |
| ah32_kv_page | smem | hip_core | PASS | 262144 item | 0.1738 | 16.128 | smem-clk64 | ISA_WMMA=0; live=1207MHz; BW=92GB/s |
| ah32_kv_page | full | hip_core | PASS | 16777216 item | 0.0555 | 350.10 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz; BW=288GB/s |
| ah33_mha_decode | smem | hip_core | PASS | 81920 product | 0.6061 | 850.62 | hw-sclk(估算) | ISA_WMMA=0; live=2741MHz |
| ah33_mha_decode | full | hip_core | PASS | 1207959552 product | 0.002846 | 18.307 | hw-sclk(估算) | ISA_WMMA=0; live=3141MHz; BW=176GB/s; 0.70TF/s |
| ah33_mha_decode | full | hipblas_fp16_wmma | PASS | 1207959552 product | 0.001014 | 6.523 | hw-sclk(估算) | ISA_WMMA=lib_external; live=3141MHz; BW=247GB/s; 1.97TF/s |
| ah33_mha_decode | full | hipblas_fp32 | PASS | 1207959552 product | 0.002689 | 17.298 | hw-sclk(估算) | ISA_WMMA=lib_external; live=3141MHz; BW=186GB/s; 0.74TF/s |
| ah34_mla_decode | full | hip_core | PASS | 1217208320 product | 0.0181 | 114.33 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz; 0.11TF/s |
| ah34_mla_decode | full | hipblas_fp16_wmma | PASS | 1217208320 product | 0.000557 | 3.143 | hw-sclk(估算) | ISA_WMMA=lib_external; live=2757MHz; BW=173GB/s; 3.59TF/s |
| ah34_mla_decode | full | hipblas_fp32 | PASS | 1217208320 product | 0.001503 | 9.479 | hw-sclk(估算) | ISA_WMMA=lib_external; live=3079MHz; BW=64GB/s; 1.33TF/s |

## Case World 套件（37 例）

| 用例 | 档位 | 实现 | 校验 | 工作量 | 耗时 (ns/项) | 核·拍 | 来源 | 实证 |
|---|---|---|---|---:|---:|---:|---|---|
| cw01_narcissus | smem | hip_core | PASS | 3686400 candidate | 0.1355 | 19.157 | smem-clk64 | ISA_WMMA=0; live=1207MHz |
| cw01_narcissus | full | hip_core | PASS | 58982400 candidate | 0.002469 | 6.100* | hw-sclk(估算) | ISA_WMMA=0; live=1207MHz; BW=20GB/s; 3.65TF/s |
| cw02_times_table | smem | hip_core | PASS | 737280 item | 0.0659 | 5.804 | smem-clk64 | ISA_WMMA=0; live=1207MHz; BW=62GB/s |
| cw02_times_table | full | hip_core | PASS | 2949120 item | 0.1431 | 803.44 | hw-sclk(估算) | ISA_WMMA=0; live=2741MHz; BW=29GB/s |
| cw03_relu | smem | hip_core | PASS | 262144 item | 0.002670 | 8.156 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=2996GB/s; 0.37TF/s |
| cw03_relu | full | hip_core | PASS | 8388608 item | 0.0285 | 160.94 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=281GB/s |
| cw04_clip0_1 | smem | hip_core | PASS | 262144 item | 0.003242 | 8.243 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=2467GB/s; 0.62TF/s |
| cw04_clip0_1 | full | hip_core | PASS | 8388608 item | 0.0285 | 160.11 | hw-sclk(估算) | ISA_WMMA=0; live=2741MHz; BW=280GB/s |
| cw05_topk | smem | hip_core | PASS | 524288 item | 0.7229 | 98.581 | smem-clk64 | ISA_WMMA=0; live=1207MHz |
| cw05_topk | full | hip_core | PASS | 4194304 item | 0.2188 | 1380.01 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz; BW=23GB/s |
| cw06_bfs | smem | hip_core | PASS | 262144 node | 3.090 | 1158.77 | smem-clk64 | ISA_WMMA=0; live=3079MHz |
| cw06_bfs | full | hip_core | PASS | 2097152 node | 0.2636 | 1488.28 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=16GB/s |
| cw07_dfs | smem | hip_core | PASS | 262144 node | 3.978 | 1491.00 | smem-clk64 | ISA_WMMA=0; live=3079MHz |
| cw07_dfs | full | hip_core | PASS | 2097152 node | 0.2111 | 1213.40 | hw-sclk(估算) | ISA_WMMA=0; live=2806MHz; BW=20GB/s |
| cw08_binsearch | smem | hip_core | PASS | 262144 query | 1.705 | 544.72 | smem-clk64 | ISA_WMMA=0; live=2757MHz; BW=33GB/s |
| cw08_binsearch | full | hip_core | PASS | 2097152 query | 0.2913 | 1654.55 | hw-sclk(估算) | ISA_WMMA=0; live=2773MHz; BW=247GB/s; 0.16TF/s |
| cw09_cordic | smem | hip_core | PASS | 131072 angle | 2.312 | 704.73 | smem-clk64 | ISA_WMMA=0; live=2741MHz |
| cw09_cordic | full | hip_core | PASS | 4194304 angle | 0.0773 | 439.01 | hw-sclk(估算) | ISA_WMMA=0; live=2773MHz; BW=207GB/s; 2.07TF/s |
| cw10_spmv | smem | hip_core | PASS | 491520 nnz | 0.4871 | 141.52 | smem-clk64 | ISA_WMMA=0; live=2757MHz; BW=26GB/s |
| cw10_spmv | full | hip_core | PASS | 3932160 nnz | 0.0654 | 369.48 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=192GB/s |
| cw11_spmm | smem | hip_core | PASS | 2097152 MAC | 0.1247 | 36.795 | smem-clk64 | ISA_WMMA=0; live=2757MHz; BW=10GB/s |
| cw11_spmm | full | hip_core | PASS | 16777216 MAC | 0.006881 | 38.856 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=46GB/s; 0.29TF/s |
| cw12_stencil | smem | hip_core | PASS | 524288 cell | 0.1835 | 24.331 | smem-clk64 | ISA_WMMA=0; live=2741MHz; BW=44GB/s |
| cw12_stencil | full | hip_core | PASS | 16777216 cell | 0.0301 | 171.08 | hw-sclk(估算) | ISA_WMMA=0; live=2773MHz; BW=266GB/s; 0.17TF/s |
| cw13_dgeev | smem | hip_core | PASS | 4096 matrix | 64.136 | 8183.81 | smem-clk64 | ISA_WMMA=0; prop=2740MHz |
| cw13_dgeev | full | hip_core | PASS | 65536 matrix | 1.283 | 7246.06 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=65GB/s; 0.42TF/s |
| cw14_lin_interp | smem | hip_core | PASS | 16777216 knot | 0.0200 | 6.218 | smem-clk64 | ISA_WMMA=0; prop=2740MHz |
| cw14_lin_interp | full | hip_core | PASS | 4194304 knot | 0.007999 | 44.906 | hw-sclk(估算) | ISA_WMMA=0; live=2741MHz; BW=16GB/s; 0.13TF/s |
| cw15_lagrange | smem | hip_core | PASS | 14680064 factor | 0.0156 | 1.903 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; 0.28TF/s |
| cw15_lagrange | full | hip_core | PASS | 8650752 factor | 0.0126 | 31.224* | hw-sclk(估算) | ISA_WMMA=0; live=1207MHz; 0.33TF/s |
| cw16_lsq_linear | smem | hip_core | PASS | 262144 pair | 0.0692 | 15.708 | smem-clk64 | ISA_WMMA=0; live=2741MHz; BW=123GB/s |
| cw16_lsq_linear | full | hip_core | PASS | 4194304 pair | 0.5523 | 3552.46 | hw-sclk(估算) | ISA_WMMA=0; live=3141MHz; BW=15GB/s |
| cw17_solve3 | smem | hip_core | PASS | 32768 system | 3.784 | 396.94 | smem-clk64 | ISA_WMMA=0; live=1207MHz; BW=17GB/s |
| cw17_solve3 | full | hip_core | PASS | 65536 system | 0.4585 | 1133.15* | hw-sclk(估算) | ISA_WMMA=0; live=1207MHz; BW=140GB/s; 0.13TF/s |
| cw18_warp_affine | smem | hip_core | PASS | 524288 pixel | 0.0968 | 21.335 | smem-clk64 | ISA_WMMA=0; live=2741MHz; BW=83GB/s; 0.19TF/s |
| cw18_warp_affine | full | hip_core | PASS | 16777216 pixel | 0.0297 | 171.96 | hw-sclk(估算) | ISA_WMMA=0; live=2823MHz; BW=269GB/s; 0.61TF/s |
| cw19_maxpool1d | smem | hip_core | PASS | 262016 window | 0.1155 | 20.160 | smem-clk64 | ISA_WMMA=0; live=2741MHz; BW=104GB/s |
| cw19_maxpool1d | full | hip_core | PASS | 8388607 window | 0.0428 | 241.95 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=280GB/s |
| cw20_maxpool2d | smem | hip_core | PASS | 131072 window | 0.3872 | 42.291 | smem-clk64 | ISA_WMMA=0; live=2741MHz; BW=52GB/s |
| cw20_maxpool2d | full | hip_core | PASS | 4194304 window | 0.0686 | 387.38 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=292GB/s |
| cw21_l2dist | smem | hip_core | PASS | 524288 pair | 0.2467 | 26.933 | smem-clk64 | ISA_WMMA=0; live=1207MHz; BW=33GB/s |
| cw21_l2dist | full | hip_core | PASS | 16777216 pair | 0.0307 | 197.32 | hw-sclk(估算) | ISA_WMMA=0; live=3141MHz; BW=261GB/s |
| cw23_search_topk | smem | hip_core | PASS | 524288 candidate | 0.3505 | 98.302 | smem-clk64 | ISA_WMMA=0; live=2741MHz; BW=14GB/s |
| cw23_search_topk | full | hip_core | PASS | 4194304 candidate | 0.3067 | 1947.18 | hw-sclk(估算) | ISA_WMMA=0; live=3100MHz; BW=16GB/s |
| cw24_batchnorm | smem | hip_core | PASS | 524288 item | 0.0874 | 8.110 | smem-clk64 | ISA_WMMA=0; live=1207MHz; BW=92GB/s |
| cw24_batchnorm | full | hip_core | PASS | 16777216 item | 0.0283 | 171.57 | hw-sclk(估算) | ISA_WMMA=0; live=2964MHz; BW=283GB/s; 0.14TF/s |
| cw25_rle_enc | smem | hip_core | PASS | 196608 item | 1.446 | 437.14 | smem-clk64 | ISA_WMMA=0; live=2741MHz |
| cw25_rle_enc | full | hip_core | PASS | 8388608 item | 0.5191 | 3274.02 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz; BW=11GB/s |
| cw26_rle_dec | smem | hip_core | PASS | 389184 out_item | 0.3311 | 84.521 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=21GB/s |
| cw26_rle_dec | full | hip_core | PASS | 8271984 out_item | 0.7741 | 4882.12 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz |
| cw27_rle2d_enc | smem | hip_core | PASS | 196608 pixel | 0.7632 | 205.42 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=10GB/s |
| cw27_rle2d_enc | full | hip_core | PASS | 8388608 pixel | 0.2491 | 1571.08 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz; BW=25GB/s |
| cw28_rs_enc | smem | hip_core | PASS | 491520 symbol | 1.681 | 588.98 | smem-clk64 | ISA_WMMA=0; prop=2740MHz |
| cw28_rs_enc | full | hip_core | PASS | 983040 symbol | 0.0529 | 297.25 | hw-sclk(估算) | ISA_WMMA=0; live=2741MHz; BW=33GB/s; 0.28TF/s |
| cw29_rs_dec | smem | hip_core | PASS | 491520 symbol | 1.140 | 377.11 | smem-clk64 | ISA_WMMA=0; prop=2740MHz |
| cw29_rs_dec | full | hip_core | PASS | 983040 symbol | 0.0590 | 145.81* | hw-sclk(估算) | ISA_WMMA=0; live=1207MHz; BW=38GB/s; 0.16TF/s |
| cw30_fir | smem | hip_core | PASS | 262144 sample | 0.6411 | 177.93 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=13GB/s |
| cw30_fir | full | hip_core | PASS | 4194304 sample | 0.0525 | 296.71 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=152GB/s; 1.22TF/s |
| cw31_kalman | smem | hip_core | PASS | 196608 sample | 0.4222 | 83.303 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=28GB/s |
| cw31_kalman | full | hip_core | PASS | 4194304 sample | 0.5610 | 3632.41 | hw-sclk(估算) | ISA_WMMA=0; live=3162MHz; BW=21GB/s |
| cw32_huff_enc | smem | hip_core | PASS | 16384 symbol | 62.915 | 23788.13 | smem-clk64 | ISA_WMMA=0; prop=2740MHz |
| cw32_huff_enc | full | hip_core | PASS | 1048576 symbol | 4.844 | 30547.24 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz |
| cw33_huff_dec | smem | hip_core | PASS | 1048576 symbol | 2.295 | 884.87 | smem-clk64 | ISA_WMMA=0; prop=2740MHz |
| cw33_huff_dec | full | hip_core | PASS | 4194304 symbol | 0.2366 | 1491.88 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz |
| cw34_pkt_proc | smem | hip_core | PASS | 32768 packet | 5.119 | 1438.41 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=13GB/s |
| cw34_pkt_proc | full | hip_core | PASS | 1048576 packet | 0.2578 | 638.67* | hw-sclk(估算) | ISA_WMMA=0; live=1210MHz; BW=248GB/s |
| cw35_bpc | smem | hip_core | PASS | 196608 word | 0.5455 | 131.41 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=28GB/s |
| cw35_bpc | full | hip_core | PASS | 4194304 word | 0.0889 | 501.75 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=141GB/s |
| cw36_matadd | smem | hip_core | PASS | 229376 item | 0.0656 | 12.120 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=183GB/s |
| cw36_matadd | full | hip_core | PASS | 16777216 item | 0.0402 | 231.02 | hw-sclk(估算) | ISA_WMMA=0; live=2806MHz; BW=299GB/s |
| cw37_knn | smem | hip_core | PASS | 131072 point | 0.8850 | 89.727 | smem-clk64 | ISA_WMMA=0; prop=2740MHz; BW=11GB/s |
| cw37_knn | full | hip_core | PASS | 4194304 point | 3.323 | 20957.46 | hw-sclk(估算) | ISA_WMMA=0; live=3079MHz |
| cw38_gauss_elim | smem | hip_core | PASS | 16384 system | 12.805 | 3611.54 | smem-clk64 | ISA_WMMA=0; prop=2740MHz |
| cw38_gauss_elim | full | hip_core | PASS | 65536 system | 1.432 | 8086.12 | hw-sclk(估算) | ISA_WMMA=0; live=2757MHz; BW=70GB/s |

