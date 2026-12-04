#!/usr/bin/env bash
# 供本包脚本 source，也可被其他工程 source 后复用路径。
# 用法: source /path/to/gemmini_test_env/env.sh
if [[ -n "${BASH_SOURCE[0]:-}" ]]; then
    GEMMINI_KIT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
else
    GEMMINI_KIT_ROOT="$(cd -- "$(dirname -- "$0")" && pwd)"
fi

export GEMMINI_KIT_ROOT
export GEMMINI_INCLUDE="${GEMMINI_KIT_ROOT}/third_party/gemmini"
export GEMMINI_LIB="${GEMMINI_KIT_ROOT}/runtime/lib"
export GEMMINI_SPECS="${GEMMINI_LIB}/htif_nano.specs"
export GEMMINI_SIM="${SIM_BIN:-${GEMMINI_KIT_ROOT}/sim/simulator-chipyard.harness-GemminiRocketConfig}"

if [[ -z "${RISCV_GCC:-}" ]]; then
    if [[ -x "/opt/riscv-unified/bin/riscv64-unknown-elf-gcc" ]]; then
        RISCV_GCC="/opt/riscv-unified/bin/riscv64-unknown-elf-gcc"
    elif command -v riscv64-unknown-elf-gcc >/dev/null 2>&1; then
        RISCV_GCC="$(command -v riscv64-unknown-elf-gcc)"
    fi
fi
export RISCV_GCC

# 其他工程编译自己的 Gemmini 程序时，可直接展开这组参数。
GEMMINI_CFLAGS="-O2 -g -std=gnu99 -march=rv64gc -mabi=lp64d -mcmodel=medany -ffast-math -fno-common -fno-builtin-printf -I${GEMMINI_INCLUDE}"
GEMMINI_LDFLAGS="-specs=${GEMMINI_SPECS} -L${GEMMINI_LIB}"
export GEMMINI_CFLAGS GEMMINI_LDFLAGS
