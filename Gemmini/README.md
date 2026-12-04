# Gemmini 参考硬件评测

本目录提供 `GemminiRocketConfig` 的独立冒烟环境和批量算子评测。平台由 Rocket RV64GC 标量核及 16×16 INT8→INT32 RoCC 脉动阵列组成。

## 目录

| 路径 | 内容 |
|---|---|
| `src/<suite>/`、`common/` | 按套件组织的评测驱动及公共计时、校验代码 |
| `run/scripts/` | 批量运行、RoCC 指令审计和补测报告生成 |
| `run/configs/` | Gemmini 用例规格、支持的执行路径和远端配置 |
| `run/log/` | 平台环境、汇总和 CSV/JSON，原始批次在 `cases/<run_id>/` |
| `doc/` | 冒烟环境说明、实测口径及优化记录 |
| `env.sh`、`run.sh`、`tests/`、`runtime/`、`sim/`、`third_party/` | 原有的独立冒烟环境和运行依赖 |

## 查看数据

- [逐用例结果](run/log/summary.md) · [CSV](run/log/results.csv) · [JSON](run/log/results.json)
- [片上驻留及矩阵调用补测](run/log/normalized_summary.md)
- [平台环境和数据来源](run/log/env.json) · [架构与优化记录](doc/optimization.md)

评测覆盖共享的 79 个注册用例，并保留 MHA Prefill、位平面压缩各一项补充规格和一项 RoCC 冒烟。汇总从原有 SWD 实测批次重建。保留汇总所引用的批次和 14 项补测日志，完整的 SWD 基线仍留在原提交。两条执行路径标为 Rocket 标量和 Gemmini RoCC，双轨端到端倍率以 Rocket 为基准。矩阵调用的 `1/MFU` 和片上驻留吞吐见补测报告。

## 运行方式

### 单程序冒烟

在本目录执行 `./run.sh --dim 16`。需要 RISC-V 裸机 GCC。运行仿真还需宿主能加载 Verilator 的共享库（包括 `libriscv.so` 和 `libdramsim.so`）。可用 `./run.sh --build-only` 只验证交叉编译。 [环境和单程序用法](doc/environment.md)

### 批量评测

当本目录位于 `ref_hw/Gemmini` 时，从本目录执行：

```bash
python3 run/scripts/run_gemmini.py --list
python3 run/scripts/run_gemmini.py --benchmarks --list
```

评测默认从同级 `ref_c/` 读取共享 C 参考。批量执行使用 SSH 连接 `run/configs/host.json` 配置的 s202 仿真环境。可通过 `--user`、`GEMMINI_SSH_USER` 或 `run/configs/host.local.json` 提供 SSH 用户名。

```bash
python3 run/scripts/run_gemmini.py --probe
python3 run/scripts/run_gemmini.py --case smoke_matmul --no-publish
python3 run/scripts/run_gemmini.py --all --no-publish
```

在独立的本地整理目录中，可为运行命令加 `--ref-root /path/to/ref_hw` 指向已克隆的参考仓库。新测结果存入当次批次目录。完整运行成功后默认会更新顶层汇总，保留现有汇总时使用 `--no-publish`。

补测和报告重建：

```bash
python3 run/scripts/run_gemmini.py --benchmarks --case ah16_gemm_full_64
python3 run/scripts/report_benchmarks.py --output run/log/normalized_summary.md
```

新增共享用例时，在 `src/<suite>/` 放置驱动并在 `run/configs/cases.json` 登记，沿用 `ref_c/` 的参考实现，记录规格、执行路径、校验方式和有效工作量。性能补测使用 `run/configs/benchmarks.json`，同时注明计时边界。
