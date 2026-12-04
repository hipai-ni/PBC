# Gemmini 测试结果

- **结果** 82 个用例，94/94 项任务 PASS。
- **平台** `s202` · Gemmini Verilator · `GemminiRocketConfig`。
- **归档来源** 12 个实测批次。汇总生成于 2026-12-04T10:39:04。

## Gemmini 端到端加速对比

可比较 12 个用例。RoCC 更快 5 个、更慢 7 个、持平 0 个。

## 逐用例端到端结果

数值表示通过校验的结果，格式为 **E2E 拍数（拍/工作项）**。点击拍数或状态查看原始日志。`—` 在路径列表示该用例未配置此路径。已配置但本次无记录的路径标为 `未运行`。

本机加速比按同口径的 Rocket E2E ÷ Gemmini RoCC E2E 计算。

### smoke

| 用例 | 实测规格 | 工作量 | Rocket 标量 | Gemmini RoCC | 本机加速比 |
|---|---|---|---:|---:|---:|
| `smoke_matmul` | 16x16x16 INT8 matmul (C=A*I) | 4,096 MAC | — | [527（0.1287）](cases/20261202_115145_1c09cd_baseline_full47/smoke_matmul_rocc.sim.log) | — |

### l1

| 用例 | 实测规格 | 工作量 | Rocket 标量 | Gemmini RoCC | 本机加速比 |
|---|---|---|---:|---:|---:|
| `l1_simple` | N=16 INT32 add scalar (+wrap/len<=0 checks) | 16 item | [156（9.7500）](cases/20261202_115145_1c09cd_baseline_full47/l1_simple_scalar.sim.log) | — | — |
| `l1_compute` | N=16 UINT32 swap16 (addr_start=16) | 16 item | [205（12.8125）](cases/20261202_115145_1c09cd_baseline_full47/l1_compute_scalar.sim.log) | — | — |
| `l1_branch1` | N=32 UINT32 shl+sat branch (+edge/len<=0 checks) | 32 item | [363（11.3438）](cases/20261202_115145_1c09cd_baseline_full47/l1_branch1_scalar.sim.log) | — | — |
| `l1_branch2` | N=16 UINT32 zero-run RLE (out_len=24) | 16 item | [308（19.2500）](cases/20261202_115145_1c09cd_baseline_full47/l1_branch2_scalar.sim.log) | — | — |
| `l1_mlayer` | M=8 K=16 N=16 matmul | 2,048 MAC | [22,563（11.0171）](cases/20261203_101020_4fea7d_phase_timing/l1_mlayer_scalar.sim.log) | [4,148（2.0254）](cases/20261203_101020_4fea7d_phase_timing/l1_mlayer_rocc.sim.log) | 5.44× |
| `l1_branch3` | in_cap=32 checked=17 out_len=15 var-while | 15 item | [303（20.2000）](cases/20261202_115145_1c09cd_baseline_full47/l1_branch3_scalar.sim.log) | — | — |
| `l1_dep` | N=32 UINT32 Fibonacci serial recurrence | 32 item | [249（7.7812）](cases/20261202_115145_1c09cd_baseline_full47/l1_dep_scalar.sim.log) | — | — |
| `l1_indirect` | N=32 signed indices (28 valid updates) histogram | 32 item | [678（21.1875）](cases/20261202_115145_1c09cd_baseline_full47/l1_indirect_scalar.sim.log) | — | — |

### aihot_fp32

| 用例 | 实测规格 | 工作量 | Rocket 标量 | Gemmini RoCC | 本机加速比 |
|---|---|---|---:|---:|---:|
| `ah01_ew_add` | N=64 FP32 elementwise add | 64 item | [824（12.8750）](cases/20261202_142836_f8925b_tiny_attn_add_rocc_compare/ah01_ew_add_scalar.sim.log) | [4,489（70.1406）](cases/20261202_142836_f8925b_tiny_attn_add_rocc_compare/ah01_ew_add_rocc.sim.log) | 0.18× |
| `ah02_scaling` | N=64 FP32 scaling | 64 item | [712（11.1250）](cases/20261202_141743_c1d3e4_reduction_mla_rocc_compare/ah02_scaling_scalar.sim.log) | [3,779（59.0469）](cases/20261202_141743_c1d3e4_reduction_mla_rocc_compare/ah02_scaling_rocc.sim.log) | 0.19× |
| `ah03_ew_silu` | N=64 FP32 SiLU | 64 item | [16,804（262.5625）](cases/20261202_115145_1c09cd_baseline_full47/ah03_ew_silu_scalar.sim.log) | — | — |
| `ah04_swiglu` | N=64 FP32 SwiGLU | 64 item | [16,532（258.3125）](cases/20261202_115145_1c09cd_baseline_full47/ah04_swiglu_scalar.sim.log) | — | — |
| `ah05_reduce` | 32x32 FP32 row sum reduce (1024 inputs) | 1,024 item | [6,640（6.4844）](cases/20261202_141743_c1d3e4_reduction_mla_rocc_compare/ah05_reduce_scalar.sim.log) | [15,760（15.3906）](cases/20261202_141743_c1d3e4_reduction_mla_rocc_compare/ah05_reduce_rocc.sim.log) | 0.42× |
| `ah06_argmax` | 8x8 FP32 row argmax (64 inputs) | 64 item | [953（14.8906）](cases/20261202_115145_1c09cd_baseline_full47/ah06_argmax_scalar.sim.log) | — | — |
| `ah07_cumsum` | N=64 FP32 prefix cumsum | 64 item | [696（10.8750）](cases/20261202_115145_1c09cd_baseline_full47/ah07_cumsum_scalar.sim.log) | — | — |
| `ah08_rmsnorm` | 16x16 FP32 RMSNorm (256 outputs) | 256 item | [8,522（33.2891）](cases/20261202_115145_1c09cd_baseline_full47/ah08_rmsnorm_scalar.sim.log) | — | — |
| `ah09_rewards` | G=64 FP32 GRPO rewards norm | 64 item | [2,563（40.0469）](cases/20261202_115145_1c09cd_baseline_full47/ah09_rewards_scalar.sim.log) | — | — |
| `ah10_transpose` | 32x32 FP32 transpose (1024 outputs) | 1,024 item | [8,665（8.4619）](cases/20261202_115145_1c09cd_baseline_full47/ah10_transpose_scalar.sim.log) | — | — |
| `ah11_rope` | 32x32 FP32 RoPE (1024 outputs) | 1,024 item | [10,937（10.6807）](cases/20261202_115145_1c09cd_baseline_full47/ah11_rope_scalar.sim.log) | — | — |
| `ah12_causal_mask` | 16x16 FP32 causal mask (upper=-inf exact check) | 256 item | [2,291（8.9492）](cases/20261202_115145_1c09cd_baseline_full47/ah12_causal_mask_scalar.sim.log) | — | — |
| `ah13_gather` | 32x32 FP32 gather from 64x32 table (1024 outputs) | 1,024 item | [7,021（6.8564）](cases/20261202_115145_1c09cd_baseline_full47/ah13_gather_scalar.sim.log) | — | — |
| `ah14_index_add` | 16x16 FP32 index_add (256 updates) | 256 item | [3,472（13.5625）](cases/20261202_115145_1c09cd_baseline_full47/ah14_index_add_scalar.sim.log) | — | — |
| `ah15_gemv` | 16x16 FP32/INT8-scaled GEMV (256 MAC) | 256 MAC | [3,141（12.2695）](cases/20261203_101020_4fea7d_phase_timing/ah15_gemv_scalar.sim.log) | [5,620（21.9531）](cases/20261203_101020_4fea7d_phase_timing/ah15_gemv_rocc.sim.log) | 0.56× |
| `ah16_gemm` | M=8 N=8 K=16 FP32/INT8-scaled gemm | 1,024 MAC | [12,447（12.1553）](cases/20261202_115145_1c09cd_baseline_full47/ah16_gemm_scalar.sim.log) | [7,504（7.3281）](cases/20261202_115145_1c09cd_baseline_full47/ah16_gemm_rocc.sim.log) | 1.66× |
| `ah17_maxpool2d` | 1x1x8x8 2x2 stride=2 FP32 MaxPool2D (64 inputs) | 64 item | [1,885（29.4531）](cases/20261202_115145_1c09cd_baseline_full47/ah17_maxpool2d_scalar.sim.log) | — | — |
| `ah18_safety_softmax` | 4x16 FP32 safety softmax (64 inputs) | 64 item | [16,664（260.3750）](cases/20261202_115145_1c09cd_baseline_full47/ah18_safety_softmax_scalar.sim.log) | — | — |
| `ah19_online_softmax` | cols=32 chunk=8 FP32 online softmax | 32 item | [9,374（292.9375）](cases/20261202_115145_1c09cd_baseline_full47/ah19_online_softmax_scalar.sim.log) | — | — |
| `ah20_topk` | 16x16 K=8 FP32 TopK (256 inputs) | 256 item | [39,596（154.6719）](cases/20261202_115145_1c09cd_baseline_full47/ah20_topk_scalar.sim.log) | — | — |
| `ah21_turboquant` | 1x2 INT32 TurboQuant (integer placeholder contract) | 2 item | [339（169.5000）](cases/20261202_115145_1c09cd_baseline_full47/ah21_turboquant_scalar.sim.log) | — | — |
| `ah22_gaussian` | N=64 FP32 Box-Muller Gaussian | 64 item | [28,118（439.3438）](cases/20261202_115145_1c09cd_baseline_full47/ah22_gaussian_scalar.sim.log) | — | — |
| `ah23_convolution` | N1/C2/OC2/6x6 3x3 valid conv (576 MAC) | 576 MAC | [13,682（23.7535）](cases/20261202_115145_1c09cd_baseline_full47/ah23_convolution_scalar.sim.log) | [12,420（21.5625）](cases/20261202_115145_1c09cd_baseline_full47/ah23_convolution_rocc.sim.log) | 1.10× |
| `ah24_bp` | M8/K16/N8 BP dX+dW (2048 MAC) | 2,048 MAC | [26,974（13.1709）](cases/20261202_115145_1c09cd_baseline_full47/ah24_bp_scalar.sim.log) | [13,363（6.5249）](cases/20261202_115145_1c09cd_baseline_full47/ah24_bp_rocc.sim.log) | 2.02× |
| `ah25_flash_attn` | B1/H2/S16/Dh16 FP32 FlashAttention (noncausal) | 16,384 MAC | [319,810（19.5197）](cases/20261203_105600_9fc930_fp32_attention/ah25_flash_attn_scalar.sim.log) | — | — |
| `ah26_kvcache_attn` | B2/Hq4/Hkv2/KV16/Dh16 FP32 GQA Decode (4096 MAC) | 4,096 product | [82,439（20.1267）](cases/20261203_105600_9fc930_fp32_attention/ah26_kvcache_attn_scalar.sim.log) | — | — |
| `ah27_mha_prefill` | S8/D32/H2 FP32 MHA Prefill (35072 product) | 35,072 product | [312,659（8.9148）](cases/20261202_115145_1c09cd_baseline_full47/ah27_mha_prefill_scalar.sim.log) | — | — |
| `ah27_mha_prefill_s16_d64`<br>ref_hw `ah27_mha_prefill` | S16/D64/H4/KV_MAX32 FP32 MHA Prefill (279552 MAC + 544 score scales) | 279,552 product | [3,763,750（13.4635）](cases/20261203_105117_a6cadb_mha_prefill_s16_d64/ah27_mha_prefill_s16_d64_scalar.sim.log) | — | — |
| `ah28_mla` | DeepSeek-V2 MLA S16/D64/H4 FP32 (187168 product) | 187,168 product | [2,475,585（13.2265）](cases/20261202_142139_4fc95f_fp32_mla_rocc_compare/ah28_mla_scalar.sim.log) | [2,308,710（12.3350）](cases/20261202_142139_4fc95f_fp32_mla_rocc_compare/ah28_mla_rocc.sim.log) | 1.07× |
| `ah29_mhc` | 2x4 INT32 mHC Sinkhorn (integer placeholder contract) | 8 item | [95,001（11875.1250）](cases/20261202_115145_1c09cd_baseline_full47/ah29_mhc_scalar.sim.log) | — | — |
| `ah30_engram` | 3-item INT32 Engram lookup gate (integer placeholder contract) | 3 item | [1,618（539.3333）](cases/20261202_115145_1c09cd_baseline_full47/ah30_engram_scalar.sim.log) | — | — |
| `ah31_block_scale` | N=4 INT32 block_scale (integer contract) | 4 item | [337（84.2500）](cases/20261202_115145_1c09cd_baseline_full47/ah31_block_scale_scalar.sim.log) | — | — |
| `ah32_kv_page` | 16-item INT32 PRMT+POPC KV page intake (integer contract) | 16 item | [4,600（287.5000）](cases/20261202_115145_1c09cd_baseline_full47/ah32_kv_page_scalar.sim.log) | — | — |
| `ah33_mha_decode` | D32/H2/KV8 FP32 MHA Decode (4608 product) | 4,608 product | [43,757（9.4959）](cases/20261202_115145_1c09cd_baseline_full47/ah33_mha_decode_scalar.sim.log) | — | — |
| `ah34_mla_decode` | B4/D64/H4/KV32 FP32 MLA Batch Decode | 61,440 MAC | [904,030（14.7140）](cases/20261203_105104_590afe_mla_decode/ah34_mla_decode_scalar.sim.log) | — | — |

### case_world

| 用例 | 实测规格 | 工作量 | Rocket 标量 | Gemmini RoCC | 本机加速比 |
|---|---|---|---:|---:|---:|
| `cw01_narcissus_number`<br>ref_hw `cw01_narcissus` | INT32 Armstrong numbers (100..999, cap=8) | 900 candidate | [14,016（15.5733）](cases/20261202_132552_eca681_case_world_01_12/cw01_narcissus_number_scalar.sim.log) | — | — |
| `cw02_times_table` | INT32 triangular multiplication table (n=9) | 45 item | [397（8.8222）](cases/20261202_132552_eca681_case_world_01_12/cw02_times_table_scalar.sim.log) | — | — |
| `cw03_relu` | INT32 ReLU (n=64) | 64 item | [732（11.4375）](cases/20261202_132552_eca681_case_world_01_12/cw03_relu_scalar.sim.log) | — | — |
| `cw04_clip0_1` | FP32 clip to [0,1] (n=64) | 64 item | [1,206（18.8438）](cases/20261202_132552_eca681_case_world_01_12/cw04_clip0_1_scalar.sim.log) | — | — |
| `cw05_topk` | INT32 TopK multipass (n=10, k=4) | 10 item | [1,450（145.0000）](cases/20261202_132552_eca681_case_world_01_12/cw05_topk_scalar.sim.log) | — | — |
| `cw06_bfs` | INT32 CSR BFS (6 vertices, 7 edges, start=0) | 7 edge | [1,227（175.2857）](cases/20261202_132552_eca681_case_world_01_12/cw06_bfs_scalar.sim.log) | — | — |
| `cw07_dfs` | INT32 CSR DFS (4 vertices, 4 edges, start=0) | 4 edge | [999（249.7500）](cases/20261202_132552_eca681_case_world_01_12/cw07_dfs_scalar.sim.log) | — | — |
| `cw08_bin_search`<br>ref_hw `cw08_binsearch` | INT32 binary search (n=16, 4 queries) | 4 query | [322（80.5000）](cases/20261202_132552_eca681_case_world_01_12/cw08_bin_search_scalar.sim.log) | — | — |
| `cw09_cordic` | Q15 CORDIC (2 angles, 2 phases, 16 iterations each) | 64 iteration | [1,758（27.4688）](cases/20261202_132552_eca681_case_world_01_12/cw09_cordic_scalar.sim.log) | — | — |
| `cw10_spmv` | INT32 CSR SpMV (4x5, 8 nonzero entries) | 8 product | [290（36.2500）](cases/20261202_142610_003adc_operator_rocc_recheck/cw10_spmv_scalar.sim.log) | [2,944（368.0000）](cases/20261202_142610_003adc_operator_rocc_recheck/cw10_spmv_rocc.sim.log) | 0.10× |
| `cw11_spmm` | INT32 CSR SpMM (3x4 * 4x3, 5 nonzero entries) | 15 MAC | [719（47.9333）](cases/20261202_142610_003adc_operator_rocc_recheck/cw11_spmm_scalar.sim.log) | [2,882（192.1333）](cases/20261202_142610_003adc_operator_rocc_recheck/cw11_spmm_rocc.sim.log) | 0.25× |
| `cw12_stencil` | FP32 2D five-point Jacobi stencil (6x6) | 36 cell | [2,137（59.3611）](cases/20261202_132552_eca681_case_world_01_12/cw12_stencil_scalar.sim.log) | — | — |
| `cw13_dgeev` | 3x3 symmetric FP32 Jacobi eigensolver | 3 row | [9,343（3114.3333）](cases/20261202_132715_6c7cc9_case_world_13_38/cw13_dgeev_scalar.sim.log) | — | — |
| `cw14_linear_interpolation`<br>ref_hw `cw14_lin_interp` | N=6 knots FP32 linear interpolation, x=-2.5 | 6 knot | [191（31.8333）](cases/20261202_132715_6c7cc9_case_world_13_38/cw14_linear_interpolation_scalar.sim.log) | — | — |
| `cw15_lagrange_interpolation`<br>ref_hw `cw15_lagrange` | N=4 knots FP32 cubic Lagrange interpolation, x=0.25 | 12 factor | [820（68.3333）](cases/20261202_132715_6c7cc9_case_world_13_38/cw15_lagrange_interpolation_scalar.sim.log) | — | — |
| `cw16_least_square_linear`<br>ref_hw `cw16_lsq_linear` | N=8 FP32 least-squares samples | 8 sample | [311（38.8750）](cases/20261202_132715_6c7cc9_case_world_13_38/cw16_least_square_linear_scalar.sim.log) | — | — |
| `cw17_solve3` | 3x3 FP32 pivoted linear system | 1 system | [1,358（1358.0000）](cases/20261202_132715_6c7cc9_case_world_13_38/cw17_solve3_scalar.sim.log) | — | — |
| `cw18_warpAffine`<br>ref_hw `cw18_warp_affine` | 4x4 to 4x4 FP32 bilinear affine warp | 16 pixel | [1,926（120.3750）](cases/20261202_132715_6c7cc9_case_world_13_38/cw18_warpAffine_scalar.sim.log) | — | — |
| `cw19_MaxPool`<br>ref_hw `cw19_maxpool1d` | N=16 INT32 max pool, K=2 stride=2 | 16 item | [297（18.5625）](cases/20261202_132715_6c7cc9_case_world_13_38/cw19_MaxPool_scalar.sim.log) | — | — |
| `cw20_MaxPool2D`<br>ref_hw `cw20_maxpool2d` | 5x5 to 2x2 INT32 max pool, K=2 stride=2 | 4 window | [498（124.5000）](cases/20261202_132715_6c7cc9_case_world_13_38/cw20_MaxPool2D_scalar.sim.log) | — | — |
| `cw21_L2Distance`<br>ref_hw `cw21_l2dist` | N=32 FP32 L2 distance input pairs | 32 pair | [611（19.0938）](cases/20261202_132715_6c7cc9_case_world_13_38/cw21_L2Distance_scalar.sim.log) | — | — |
| `cw23_SearchTopK`<br>ref_hw `cw23_search_topk` | 2x6 INT32 row-wise top-3 | 12 item | [1,488（124.0000）](cases/20261202_132715_6c7cc9_case_world_13_38/cw23_SearchTopK_scalar.sim.log) | — | — |
| `cw24_BatchNorm`<br>ref_hw `cw24_batchnorm` | N=32 FP32 batch normalization | 32 item | [902（28.1875）](cases/20261202_132715_6c7cc9_case_world_13_38/cw24_BatchNorm_scalar.sim.log) | — | — |
| `cw25_rleEncode`<br>ref_hw `cw25_rle_enc` | 32 int32 words, 13 run pairs | 32 word | [510（15.9375）](cases/20261202_132715_6c7cc9_case_world_13_38/cw25_rleEncode_scalar.sim.log) | — | — |
| `cw26_rleDecode`<br>ref_hw `cw26_rle_dec` | 8 int32 run pairs, output capped at 12 words | 12 word | [300（25.0000）](cases/20261202_132715_6c7cc9_case_world_13_38/cw26_rleDecode_scalar.sim.log) | — | — |
| `cw27_rle2DEncode`<br>ref_hw `cw27_rle2d_enc` | 3x4 int32 image, output capacity 32 words | 12 pixel | [1,037（86.4167）](cases/20261202_132715_6c7cc9_case_world_13_38/cw27_rle2DEncode_scalar.sim.log) | — | — |
| `cw28_ReedSolomon_encode`<br>ref_hw `cw28_rs_enc` | GF(16) RS(15,11), 1 codeword | 11 symbol | [3,680（334.5455）](cases/20261202_132715_6c7cc9_case_world_13_38/cw28_ReedSolomon_encode_scalar.sim.log) | — | — |
| `cw29_ReedSolomon_decode`<br>ref_hw `cw29_rs_dec` | GF(16) RS(15,11), 1 symbol error | 15 symbol | [2,317（154.4667）](cases/20261202_132715_6c7cc9_case_world_13_38/cw29_ReedSolomon_decode_scalar.sim.log) | — | — |
| `cw30_fir_lowpass`<br>ref_hw `cw30_fir` | 16 int32 samples, 4 taps | 16 sample | [1,133（70.8125）](cases/20261202_142610_003adc_operator_rocc_recheck/cw30_fir_lowpass_scalar.sim.log) | [1,806（112.8750）](cases/20261202_142610_003adc_operator_rocc_recheck/cw30_fir_lowpass_rocc.sim.log) | 0.63× |
| `cw31_kalman_filter`<br>ref_hw `cw31_kalman` | 8 FP32 observations, q=0.05 r=0.25 | 8 sample | [670（83.7500）](cases/20261202_132715_6c7cc9_case_world_13_38/cw31_kalman_filter_scalar.sim.log) | — | — |
| `cw32_Huffman_encode`<br>ref_hw `cw32_huff_enc` | 18 input symbols, 7 distinct, 50 output bits | 18 symbol | [20,619（1145.5000）](cases/20261202_132715_6c7cc9_case_world_13_38/cw32_Huffman_encode_scalar.sim.log) | — | — |
| `cw33_Huffman_decode`<br>ref_hw `cw33_huff_dec` | 9 input bits, 3 leaves, 6 output symbols | 6 symbol | [519（86.5000）](cases/20261202_132715_6c7cc9_case_world_13_38/cw33_Huffman_decode_scalar.sim.log) | — | — |
| `cw34_packet_proc`<br>ref_hw `cw34_pkt_proc` | 5 packets, 3 match-action rules | 5 packet | [365（73.0000）](cases/20261202_132715_6c7cc9_case_world_13_38/cw34_packet_proc_scalar.sim.log) | — | — |
| `cw35_bitplane_compression`<br>ref_hw `cw35_bpc` | 4 int32 words, 4 DBX planes | 4 plane | [466（116.5000）](cases/20261202_132715_6c7cc9_case_world_13_38/cw35_bitplane_compression_scalar.sim.log) | — | — |
| `cw35_bitplane_compression_full`<br>ref_hw `cw35_bpc` | 32 int32 words, 32 DBX planes | 32 plane | [9,843（307.5938）](cases/20261202_133050_1d019d_operator_supplement/cw35_bitplane_compression_full_scalar.sim.log) | — | — |
| `cw36_matadd` | 64 flattened int32 elements | 64 element | [576（9.0000）](cases/20261202_133050_1d019d_operator_supplement/cw36_matadd_scalar.sim.log) | — | — |
| `cw37_NearestNeigh`<br>ref_hw `cw37_knn` | 19 int32 2D points, top 5 | 19 point | [2,902（152.7368）](cases/20261202_132715_6c7cc9_case_world_13_38/cw37_NearestNeigh_scalar.sim.log) | — | — |
| `cw38_gaussian_elim`<br>ref_hw `cw38_gauss_elim` | 4x4 FP32 linear system, partial pivoting | 1 system | [2,697（2697.0000）](cases/20261202_132715_6c7cc9_case_world_13_38/cw38_gaussian_elim_scalar.sim.log) | — | — |

## 标量基线说明

- `ah28_mla` 的表内倍率使用参数 `-DAIHOT_NO_MAIN -Dstatic=` 下的标量基线。同规模历史标量使用 `-DAIHOT_NO_MAIN`，为 2,301,468 拍（批次 `20261202_115145_1c09cd_baseline_full47`）。

## 运行记录

- 各批次编译参数 `-O2 -march=rv64gc -mabi=lp64d -fno-common -fno-builtin-printf -fno-fast-math -fno-finite-math-only -ffp-contract=off`。
- 逐任务字段见 [CSV](results.csv)，批次索引、合并记录和历史口径任务见 [JSON](results.json)。
