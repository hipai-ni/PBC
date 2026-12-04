#!/usr/bin/env bash
# Gemmini 独立测试：编译 tests/matmul_smoke.c（tiled_matmul_auto）并在
# GemminiRocketConfig 仿真器上运行。不依赖宿主工程的目录结构。
set -euo pipefail

KIT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${KIT_DIR}/env.sh"

BUILD_DIR="${KIT_DIR}/build"
DIM="${DIM:-16}"
MAX_CYCLES="${MAX_CYCLES:-100000000}"
BUILD_ONLY=0
PROGRAM_ARG=""

usage() {
    cat <<EOF
用法:
  ./run.sh                         编译并运行 tests/matmul_smoke.c
  ./run.sh matmul_smoke            按 tests/ 下的名字调用
  ./run.sh tests/matmul_smoke.c    编译并运行指定 .c
  ./run.sh /path/to/prog.c         编译并运行其他工程里的测试程序
  ./run.sh /path/to/prog.elf       直接把已有 ELF 丢进仿真器
  ./run.sh matmul_smoke --dim 32
  ./run.sh prog.c --build-only     只编译，不启动仿真器
  ./run.sh --help

测试程序需要能在本包的 HTIF 裸机环境下链接：
  #include "include/gemmini.h"
并用 tiled_matmul_auto() 或 gemmini_mvin / gemmini_compute_preloaded / gemmini_mvout。

成功标志:
  仿真器退出码为 0。
  matmul_smoke 还要求日志里出现 GEMMINI_TEST PASS。

环境变量:
  RISCV_GCC     riscv64-unknown-elf-gcc 路径
                默认 /opt/riscv-unified/bin/riscv64-unknown-elf-gcc
  SIM_BIN       仿真器路径，默认本包 sim/simulator-chipyard.harness-GemminiRocketConfig
  MAX_CYCLES    仿真周期上限，默认 100000000
  DIM           编译时定义 MAT_DIM，默认 16

产物:
  build/<程序名>.elf
  build/log/<程序名>_*.log
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dim)
            DIM="${2:-}"
            shift 2
            ;;
        --dim=*)
            DIM="${1#*=}"
            shift
            ;;
        --build-only)
            BUILD_ONLY=1
            shift
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            if [[ -n "${PROGRAM_ARG}" ]]; then
                echo "错误: 只能指定一个测试程序（已有 ${PROGRAM_ARG}，又得到 $1）" >&2
                exit 1
            fi
            PROGRAM_ARG="$1"
            shift
            ;;
    esac
done

resolve_program() {
    local arg="${1:-}"
    local cand
    if [[ -z "${arg}" ]]; then
        PROGRAM="${KIT_DIR}/tests/matmul_smoke.c"
        return
    fi
    for cand in "${arg}" "${KIT_DIR}/${arg}" "${KIT_DIR}/tests/${arg}" "${KIT_DIR}/tests/${arg}.c"; do
        if [[ -f "${cand}" ]]; then
            PROGRAM="$(readlink -f "${cand}")"
            return
        fi
    done
    echo "错误: 找不到测试程序: ${arg}" >&2
    echo "可传入 tests/ 下的名字、.c 源文件或 .elf" >&2
    exit 1
}

is_elf() {
    local magic
    [[ "${1}" == *.elf ]] && return 0
    magic="$(od -An -t x1 -N 4 -- "${1}" 2>/dev/null | tr -d ' \n')"
    [[ "${magic}" == "7f454c46" ]]
}

resolve_program "${PROGRAM_ARG}"
STEM="$(basename "${PROGRAM}")"
STEM="${STEM%.*}"

if [[ ! "${DIM}" =~ ^[0-9]+$ || "${DIM}" -lt 1 ]]; then
    echo "错误: --dim 必须是正整数，当前为 '${DIM}'" >&2
    exit 1
fi
if (( DIM % 16 != 0 )); then
    echo "警告: DIM=${DIM} 不是 16 的倍数，Gemmini 会按 DIM=16 做补齐" >&2
fi

mkdir -p "${BUILD_DIR}/log"
if is_elf "${PROGRAM}"; then
    ELF="${PROGRAM}"
    echo "== 直接运行已有 ELF: ${ELF}"
else
    if [[ "${PROGRAM}" != *.c ]]; then
        echo "错误: 测试程序既不是 .c 也不是 ELF: ${PROGRAM}" >&2
        exit 1
    fi
    if [[ -z "${RISCV_GCC:-}" || ! -x "${RISCV_GCC}" ]]; then
        echo "错误: 找不到 riscv64-unknown-elf-gcc" >&2
        echo "请安装工具链，或设置 RISCV_GCC=/绝对路径/riscv64-unknown-elf-gcc" >&2
        exit 1
    fi
    if [[ ! -f "${GEMMINI_SPECS}" ]]; then
        echo "错误: 缺少 HTIF specs: ${GEMMINI_SPECS}" >&2
        exit 1
    fi
    ELF="${BUILD_DIR}/${STEM}.elf"
    echo "== 编译测试程序  ${PROGRAM}"
    echo "   gcc: ${RISCV_GCC}"
    echo "   MAT_DIM=${DIM}"
    # shellcheck disable=SC2086
    "${RISCV_GCC}" ${GEMMINI_CFLAGS} -DMAT_DIM="${DIM}" ${GEMMINI_LDFLAGS} \
        -o "${ELF}" \
        "${PROGRAM}"
    echo "   elf: ${ELF}"
fi

if [[ "${BUILD_ONLY}" -eq 1 ]]; then
    echo "== 已跳过仿真 (--build-only)"
    exit 0
fi

if [[ ! -x "${GEMMINI_SIM}" ]]; then
    echo "错误: 仿真器不存在或不可执行: ${GEMMINI_SIM}" >&2
    echo "可设置 SIM_BIN=/绝对路径/simulator-chipyard.harness-GemminiRocketConfig" >&2
    exit 1
fi

ts="$(date +%Y%m%d_%H%M%S)"
LOG="${BUILD_DIR}/log/${STEM}_${ts}.log"
echo "== 运行仿真器"
echo "   sim: ${GEMMINI_SIM}"
echo "   log: ${LOG}"
set +e
"${GEMMINI_SIM}" "${ELF}" "+max-cycles=${MAX_CYCLES}" 2>&1 | tee "${LOG}"
rc=${PIPESTATUS[0]}
set -e
echo "== 仿真退出码 rc=${rc}"

if [[ ${rc} -ne 0 ]]; then
    echo "仿真失败 rc=${rc}，见 ${LOG}" >&2
    exit "${rc}"
fi
if [[ "${STEM}" == "matmul_smoke" ]] && ! grep -q "GEMMINI_TEST PASS" "${LOG}"; then
    echo "matmul_smoke 未看到 GEMMINI_TEST PASS，见 ${LOG}" >&2
    exit 1
fi
echo "== 运行完成 rc=0"
echo "   log: ${LOG}"
