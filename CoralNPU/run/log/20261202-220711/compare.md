# CoralNPU hardware performance

net_throughput = cycle_dut / outputs, unit cycles/output.
The timed region is the kernel call in each case.

| case | outputs | scalar dut | scalar net | vector dut | vector net | tensor dut | tensor net | scalar note | vector note | tensor note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| ah01_ew_add | 64 | 720 | 11.25 | 108 | 1.688 | 108 | 1.688 | PASS | PASS | reused vme log |
| ah02_scaling | 64 | 662 | 10.34 | 100 | 1.562 | 100 | 1.562 | PASS | PASS | reused vme log |
| ah03_ew_silu | 64 | - | - | 16614 | 259.6 | 16614 | 259.6 | source contains RVV or vtfmm; a compile flag cannot remove those instructions | PASS | reused vme log |
| ah04_swiglu | 64 | 20578 | 321.5 | 19624 | 306.6 | 19624 | 306.6 | PASS | PASS | reused vme log |
| ah05_reduce | 32 | 8496 | 265.5 | 3893 | 121.7 | 3893 | 121.7 | PASS | PASS | reused vme log |
| ah06_argmax | 8 | 1424 | 178 | 1021 | 127.6 | 1021 | 127.6 | PASS | PASS | reused vme log |
| ah07_cumsum | - | 58 | - | 58 | - | 58 | - | PASS | PASS | reused vme log |
| ah08_rmsnorm | 256 | - | - | 2615 | 10.21 | 2615 | 10.21 | source contains RVV or vtfmm; a compile flag cannot remove those instructions | PASS | reused vme log |
| ah09_rewards | - | 3058 | - | 3058 | - | 3058 | - | PASS | PASS | reused vme log |
| ah10_transpose | 1024 | - | - | 1719 | 1.679 | 1719 | 1.679 | source contains RVV or vtfmm; a compile flag cannot remove those instructions | PASS | reused vme log |
| ah11_rope | 1024 | - | - | 2393 | 2.337 | 2393 | 2.337 | source contains RVV or vtfmm; a compile flag cannot remove those instructions | PASS | reused vme log |
| ah12_causal_mask | 256 | - | - | 367 | 1.434 | 367 | 1.434 | source contains RVV or vtfmm; a compile flag cannot remove those instructions | PASS | reused vme log |
| ah13_gather | 2048 | 8626 | 4.212 | 1171 | 0.5718 | 1171 | 0.5718 | PASS | PASS | reused vme log |
| ah14_index_add | 256 | 3567 | 13.93 | 577 | 2.254 | 577 | 2.254 | PASS | PASS | reused vme log |
| ah15_gemv | 16 | 3489 | 218.1 | 1349 | 84.31 | 1349 | 84.31 | PASS | PASS | reused vme log |
| ah16_gemm | 64 | 13968 | 218.2 | 1738 | 27.16 | 1738 | 27.16 | PASS | PASS | reused vme log |
| ah17_maxpool2d | 16 | 531 | 33.19 | 1027 | 64.19 | 1027 | 64.19 | PASS | PASS | reused vme log |
| ah18_delta | 8 | 82 | 10.25 | 33 | 4.125 | 33 | 4.125 | PASS | PASS | reused vme log |
| ah18_safety_softmax | 64 | - | - | 16445 | 257 | 16445 | 257 | source contains RVV or vtfmm; a compile flag cannot remove those instructions | PASS | reused vme log |
| ah19_online_softmax | - | 335 | - | 335 | - | 335 | - | PASS | PASS | reused vme log |
| ah20_topk | - | 159 | - | 158 | - | 158 | - | PASS | PASS | reused vme log |
| ah21_turboquant | - | 167 | - | 167 | - | 167 | - | PASS | PASS | reused vme log |
| ah22_gaussian | 64 | - | - | - | - | 34944 | 546 | no scalar highmem model (ITCM 8KB) | no rvv highmem model | reused vme log |
| ah23_convolution | 32 | 7838 | 244.9 | 567 | 17.72 | 567 | 17.72 | PASS | PASS | reused vme log |
| ah24_bp | 256 | - | - | 9355 | 36.54 | 9355 | 36.54 | source contains RVV or vtfmm; a compile flag cannot remove those instructions | PASS | reused vme log |
| ah25_attn | 4 | - | - | 234 | 58.5 | 234 | 58.5 | source contains RVV or vtfmm; a compile flag cannot remove those instructions | PASS | reused vme log |
| ah25_dot | 4 | 67 | 16.75 | 162 | 40.5 | 162 | 40.5 | PASS | PASS | reused vme log |
| ah25_flash_attn | 4 | - | - | 565 | 141.2 | 565 | 141.2 | source contains RVV or vtfmm; a compile flag cannot remove those instructions | PASS | reused vme log |
| ah25_flatten_attn | 4 | - | - | 565 | 141.2 | 565 | 141.2 | source contains RVV or vtfmm; a compile flag cannot remove those instructions | PASS | reused vme log |
| ah25_mac | 4 | - | - | 91 | 22.75 | 91 | 22.75 | source contains RVV or vtfmm; a compile flag cannot remove those instructions | PASS | reused vme log |
| ah26_kvcache | 2 | 49 | 24.5 | 82 | 41 | 82 | 41 | PASS | PASS | reused vme log |
| ah26_kvcache_attn | 2 | 49 | 24.5 | 82 | 41 | 82 | 41 | PASS | PASS | reused vme log |
| ah27_mha_pipe | 128 | - | - | - | - | 555909 | 4343 | source contains RVV or vtfmm; a compile flag cannot remove those instructions | vtfmm traps on rvv_core_mini | reused vme log |
| ah27_mha_pipe_rr | 128 | - | - | - | - | 569485 | 4449 | source contains RVV or vtfmm; a compile flag cannot remove those instructions | vtfmm traps on rvv_core_mini | reused vme log |
| ah27_mha_prefill | 256 | - | - | - | - | 68811 | 268.8 | no scalar highmem model (ITCM 8KB) | no rvv highmem model | reused vme log |
| ah27_mha_scalar | 128 | 214134 | 1673 | 214134 | 1673 | 214134 | 1673 | PASS | PASS | PASS |
| ah27_mha_svt | 128 | - | - | - | - | 490162 | 3829 | source contains RVV or vtfmm; a compile flag cannot remove those instructions | vtfmm traps on rvv_core_mini | reused vme log |
| ah28_mla_pipe | - | - | - | - | - | 35949 | - | source contains RVV or vtfmm; a compile flag cannot remove those instructions | vtfmm traps on rvv_core_mini | reused vme log |
| ah29_mhc | - | 245549 | - | 245549 | - | 245549 | - | PASS | PASS | reused vme log |
| ah30_engram | - | 2232 | - | 2232 | - | 2232 | - | PASS | PASS | reused vme log |
| ah31_block_scale | - | 271 | - | 230 | - | 230 | - | PASS | PASS | reused vme log |
| ah32_kv_page | - | 11 | - | 11 | - | 11 | - | PASS | PASS | reused vme log |
| ah33_mha_decode | 32 | - | - | - | - | 10978 | 343.1 | no scalar highmem model (ITCM 8KB) | no rvv highmem model | reused vme log |

## deploy

- scalar: code: coral_scalar.h. copt: -fno-tree-vectorize is not enough. gcc still emits vsetvli for local-array copies unless march drops V: -march=rv32imf_zicsr_zifencei_zbb. sim: core_mini_axi_sim. ah18_delta, ah20_topk, ah29_mhc were rebuilt with that march after the first scalar run trapped.
- vector: code: coral_vec.h and RVV intrinsics in the .c. copt: none (march already has zve32f). sim: rvv_core_mini_axi_sim.
- tensor: highest throughput on this model is the vector program. vtfmm is a hand rewrite and is slower on these shapes. copt: none. sim: vme_core_mini_axi_sim (highmem: vme_core_mini_highmem_axi_sim).

Cases whose .c contains __riscv_ or vtfmm are not rebuilt as scalar.
A compile flag does not delete those instructions.
ah22_gaussian, ah27_mha_prefill, ah33_mha_decode need 1024KB memories.
Only the vme highmem model provides that.

