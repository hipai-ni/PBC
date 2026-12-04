# Gemmini 独立测试环境包

可将整个 `Gemmini/` 目录拷到其他工程编译并运行。测试程序调用 Gemmini 的调度接口 `tiled_matmul_auto()`，在 `GemminiRocketConfig` 仿真器上计算 `C = A * I`，并和输入矩阵比较。

本包不依赖宿主工程的 `abc.c` 或 `sw/run` 脚本。标量循环只在 Rocket 核上执行，不会使用脉动阵列；要测阵列，请跑本包里的测试。

## 目录

| 路径 | 作用 |
|------|------|
| `run.sh` | 编译并运行测试 |
| `env.sh` | 导出头文件、库、仿真器和编译参数，可供其他工程 `source` |
| `tests/matmul_smoke.c` | 测试源码，调用 `tiled_matmul_auto()` |
| `third_party/gemmini/` | Gemmini 头文件与 RoCC 指令封装 |
| `runtime/lib/` | HTIF newlib（`htif_nano.specs`、`libc_nano`、`libgloss_htif`） |
| `sim/simulator-chipyard.harness-GemminiRocketConfig` | 预置 Verilator 仿真器 |
| `build/` | 编译产物和日志（运行后生成） |

## 依赖

交叉编译使用宿主机上的 RISC-V 裸机编译器。

- 默认：`/opt/riscv-unified/bin/riscv64-unknown-elf-gcc`
- 或 PATH 中的 `riscv64-unknown-elf-gcc`
- 也可用环境变量 `RISCV_GCC` 指定

仿真器、Gemmini 头文件和 HTIF 库随包提供。仿真器为 Linux x86-64 二进制，运行还要求宿主环境能加载 `libriscv.so` 和 `libdramsim.so`。当前仿真器配置是 `int8` 输入、`int32` 累加、阵列维度 `DIM=16`。

## 拷贝后运行

```bash
cp -a Gemmini /path/to/other/project/
cd /path/to/other/project/Gemmini
chmod +x run.sh
./run.sh --dim 16
```

直接调用测试程序（名字、源文件或 ELF 都可以）：

```bash
./run.sh matmul_smoke
./run.sh tests/matmul_smoke.c
./run.sh /path/to/other/project/my_gemmini.c
./run.sh /path/to/other/project/my_gemmini.elf
./run.sh my_gemmini.c --build-only
```

`tests/` 下不带后缀的名字会自动补成 `tests/<名字>.c`。`.elf` 不再编译，直接交给仿真器。仿真器退出码为 0 即视为通过；自带的 `matmul_smoke` 还要求日志里有 `GEMMINI_TEST PASS`。

只编译、不仿真：

```bash
./run.sh --dim 16 --build-only
```

## 成功标志

日志里同时出现：

- `GEMMINI_TEST PASS`
- `mismatch = 0`
- 脚本退出码为 0

日志在 `build/log/matmul_dim<N>_*.log`。`cycles = ...` 是 `rdcycle` 读到的矩阵乘区间周期。

## 环境变量

| 变量 | 含义 | 默认 |
|------|------|------|
| `RISCV_GCC` | 编译器 | `/opt/riscv-unified/bin/riscv64-unknown-elf-gcc` |
| `SIM_BIN` | 仿真器 | 本包 `sim/` 下的 GemminiRocketConfig |
| `MAX_CYCLES` | 仿真周期上限 | `100000000` |
| `DIM` | 方阵边长 | `16`（建议 16 的倍数） |

```bash
DIM=32 MAX_CYCLES=200000000 ./run.sh
```

## 在其他工程里调用

测试源码放在任意目录即可，不必拷进本包：

```bash
/path/to/gemmini_test_env/run.sh /path/to/other/project/my_gemmini.c
```

`my_gemmini.c` 需要 `#include "include/gemmini.h"`，并通过 `tiled_matmul_auto()` 或 `gemmini_mvin` / `gemmini_compute_preloaded` / `gemmini_mvout` 使用阵列。只写普通 C 循环不会发出 RoCC 指令。

也可以自己拿环境包里的参数编译：

```bash
source /path/to/gemmini_test_env/env.sh
"${RISCV_GCC}" ${GEMMINI_CFLAGS} ${GEMMINI_LDFLAGS} -o my.elf my_gemmini.c
/path/to/gemmini_test_env/run.sh my.elf
```
