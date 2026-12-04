#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Remote GPU benchmark builder, SASS auditor, runner, and optional Nsight Compute
(ncu) collector. Supports both Linux (gcc + nvcc) and Windows (MSVC cl + nvcc)
GPU hosts using Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    import resource  # Unix only
except ImportError:
    resource = None


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "ref_c" / "cases.json"
IS_WIN = os.name == "nt"

NCU_METRICS = [
    "sm__cycles_elapsed.max",
    "sm__cycles_elapsed.avg",
    "gpc__cycles_elapsed.max",
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "smsp__inst_executed_pipe_tensor.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
]


def run_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    timeout: int = 600,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd or ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def find_vcvars64() -> Path | None:
    if not IS_WIN:
        return None
    candidates = [
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    # Fallback search via vswhere
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.is_file():
        proc = run_cmd(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            timeout=30,
        )
        for line in proc.stdout.splitlines():
            p = Path(line.strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if p.is_file():
                return p
    return None


def capture_msvc_env() -> dict[str, str]:
    """Load vcvars64.bat environment once on Windows so cl.exe and nvcc.exe have INCLUDE/LIB/PATH."""
    base_env = os.environ.copy()
    if not IS_WIN:
        return base_env
    if base_env.get("VSCMD_VER") and base_env.get("INCLUDE") and base_env.get("LIB"):
        return base_env
    vcvars = find_vcvars64()
    if not vcvars:
        return base_env
    cmd = f'cmd /c ""{vcvars}" >nul 2>&1 && set"'
    proc = subprocess.run(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if proc.returncode != 0:
        return base_env
    new_env = base_env.copy()
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k:
                new_env[k] = v
    return new_env


def resolve_tool(name: str, env: dict[str, str] | None = None) -> str | None:
    path_str = (env or os.environ).get("PATH")
    found = shutil.which(name, path=path_str)
    if found:
        return found
    if IS_WIN and name == "ncu":
        for p in sorted(
            Path(r"C:\Program Files\NVIDIA Corporation").glob("Nsight Compute*/ncu.bat"),
            reverse=True,
        ):
            if p.is_file():
                return str(p)
    return None


def slugify(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    return s or "gpu"


def _to_float(val: str) -> float | None:
    s = val.strip().replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def query_nvidia_smi(device: int) -> dict[str, Any]:
    info: dict[str, Any] = {
        "available": False,
        "gpu_name": "unknown",
        "driver_version": "unknown",
        "compute_cap": "",
        "clocks_sm_mhz": None,
        "clocks_max_sm_mhz": None,
        "mem_total_mib": None,
        "temp_c": None,
    }
    smi_bin = resolve_tool("nvidia-smi")
    if not smi_bin:
        return info
    cmd = [
        smi_bin,
        f"--id={device}",
        "--query-gpu=name,driver_version,compute_cap,clocks.current.sm,clocks.max.sm,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    proc = run_cmd(cmd, timeout=30)
    if proc.returncode != 0 or not proc.stdout.strip():
        return info
    line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) >= 7:
        info["available"] = True
        info["gpu_name"] = parts[0]
        info["driver_version"] = parts[1]
        info["compute_cap"] = parts[2]
        info["clocks_sm_mhz"] = _to_float(parts[3])
        info["clocks_max_sm_mhz"] = _to_float(parts[4])
        info["mem_total_mib"] = _to_float(parts[5])
        info["temp_c"] = _to_float(parts[6])
    return info


def query_live_sm_clock(device: int) -> float | None:
    smi_bin = resolve_tool("nvidia-smi")
    if not smi_bin:
        return None
    proc = run_cmd(
        [
            smi_bin,
            f"--id={device}",
            "--query-gpu=clocks.current.sm",
            "--format=csv,noheader,nounits",
        ],
        timeout=15,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return _to_float(proc.stdout.strip().splitlines()[0])


def query_nvcc_version(env: dict[str, str]) -> str:
    nvcc_bin = resolve_tool("nvcc", env)
    if not nvcc_bin:
        return "missing"
    proc = run_cmd([nvcc_bin, "--version"], timeout=15, env=env)
    for line in proc.stdout.splitlines():
        if "release" in line.lower():
            return line.strip()
    return proc.stdout.strip()[:120]


def detect_git_commit() -> str:
    if shutil.which("git") and (ROOT / ".git").exists():
        proc = run_cmd(["git", "rev-parse", "--short", "HEAD"], timeout=15)
        if proc.returncode == 0:
            return proc.stdout.strip()
    return "unknown"


def resolve_arch(user_arch: str, smi: dict[str, Any]) -> str:
    if user_arch and user_arch != "auto":
        return user_arch
    cap = smi.get("compute_cap", "")
    m = re.match(r"^(\d+)\.(\d+)$", cap)
    if m:
        return f"sm_{m.group(1)}{m.group(2)}"
    return "native"


def audit_binary_sass(bin_path: Path, env: dict[str, str]) -> dict[str, Any]:
    """Static SASS audit via cuobjdump: counts FP32/INT32/SFU/TensorCore ops."""
    cuobjdump_bin = resolve_tool("cuobjdump", env)
    result: dict[str, Any] = {
        "tool_available": bool(cuobjdump_bin),
        "total_insts": 0,
        "fp32_insts": 0,
        "int32_insts": 0,
        "sfu_insts": 0,
        "tc_insts": 0,
        "kernels": {},
        "raw_error": "",
    }
    if not cuobjdump_bin:
        result["raw_error"] = "cuobjdump not found in PATH"
        return result

    proc = run_cmd([cuobjdump_bin, "--dump-sass", str(bin_path)], timeout=120, env=env)
    if proc.returncode != 0:
        result["raw_error"] = proc.stdout.strip()[:400]
        return result

    cur_kernel = "<global>"
    re_func = re.compile(r"Function\s*:\s*(\S+)")
    re_inst = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?P\d+\s+)?([A-Z0-9_]+)")

    tc_prefixes = (
        "HMMA",
        "IMMA",
        "DMMA",
        "QMMA",
        "GMMA",
        "WGMMA",
        "BMMA",
        "OMMA",
        "UTC",
    )
    fp32_prefixes = ("FFMA", "FADD", "FMUL", "FMNMX", "FSETP", "FSEL")
    int32_prefixes = (
        "IMAD",
        "IADD",
        "IMUL",
        "ISETP",
        "IABS",
        "IMNMX",
        "LOP",
        "SHF",
        "LEA",
    )

    for line in proc.stdout.splitlines():
        mf = re_func.search(line)
        if mf:
            cur_kernel = mf.group(1)
            result["kernels"].setdefault(
                cur_kernel, {"total": 0, "fp32": 0, "int32": 0, "sfu": 0, "tc": 0}
            )
            continue
        mi = re_inst.search(line)
        if not mi:
            continue
        op = mi.group(1)
        kstats = result["kernels"].setdefault(
            cur_kernel, {"total": 0, "fp32": 0, "int32": 0, "sfu": 0, "tc": 0}
        )
        kstats["total"] += 1
        result["total_insts"] += 1
        if op.startswith(tc_prefixes):
            kstats["tc"] += 1
            result["tc_insts"] += 1
        elif op.startswith("MUFU"):
            kstats["sfu"] += 1
            result["sfu_insts"] += 1
        elif op.startswith(fp32_prefixes):
            kstats["fp32"] += 1
            result["fp32_insts"] += 1
        elif op.startswith(int32_prefixes):
            kstats["int32"] += 1
            result["int32_insts"] += 1

    return result


def parse_ncu_csv(output: str) -> list[dict[str, Any]]:
    """Parse `ncu --csv` output into per-kernel-launch metric dicts."""
    lines = output.splitlines()
    csv_start = None
    for idx, line in enumerate(lines):
        if line.startswith('"ID","Process ID"') or line.startswith("ID,Process ID"):
            csv_start = idx
            break
    if csv_start is None:
        return []

    reader = csv.DictReader(io.StringIO("\n".join(lines[csv_start:])))
    launches: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for row in reader:
        lid = row.get("ID", "")
        kname = row.get("Kernel Name", "")
        mname = row.get("Metric Name", "")
        mval = row.get("Metric Value", "")
        if not lid or not mname:
            continue
        if lid not in launches:
            launches[lid] = {"id": lid, "kernel_name": kname, "metrics": {}}
            order.append(lid)
        num = _to_float(mval)
        launches[lid]["metrics"][mname] = num if num is not None else mval
    return [launches[k] for k in order]


def probe_ncu_permission(
    sample_bin: Path, device: int, env: dict[str, str]
) -> tuple[bool, str]:
    ncu_bin = resolve_tool("ncu", env)
    if not ncu_bin:
        return False, "ncu not found in PATH"
    cmd = [
        ncu_bin,
        "--csv",
        "--metrics",
        "sm__cycles_elapsed.max",
        "--launch-count",
        "1",
        str(sample_bin),
        "--device",
        str(device),
        "--tier",
        "smem",
        "--warmup",
        "0",
        "--iters",
        "1",
        "--verify",
        "0",
        "--json",
    ]
    proc = run_cmd(cmd, timeout=180, env=env)
    if proc.returncode != 0:
        reason = "ncu returned non-zero"
        for line in proc.stdout.splitlines():
            if (
                "ERR_" in line
                or "permission" in line.lower()
                or "error" in line.lower()
            ):
                reason = line.strip()[:240]
                break
        return False, reason
    launches = parse_ncu_csv(proc.stdout)
    if not launches or "sm__cycles_elapsed.max" not in launches[0]["metrics"]:
        return False, "ncu ran but produced no cycle metrics"
    return True, "ok"


def run_ncu_for_case(
    bin_path: Path,
    case_args: list[str],
    device: int,
    log_path: Path,
    env: dict[str, str],
    aggregate: str = "last",
) -> dict[str, Any] | None:
    ncu_bin = resolve_tool("ncu", env)
    if not ncu_bin:
        return None
    extra = ["--ncu-mode"] if aggregate == "sum" else []
    cmd = [
        ncu_bin,
        "--csv",
        "--metrics",
        ",".join(NCU_METRICS),
        str(bin_path),
        "--device",
        str(device),
        *case_args,
        *extra,
        "--warmup",
        "0",
        "--iters",
        "1",
        "--verify",
        "0",
        "--json",
    ]
    proc = run_cmd(cmd, timeout=600, env=env)
    log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        return None
    launches = parse_ncu_csv(proc.stdout)
    if not launches:
        return None
    filtered = [
        x
        for x in launches
        if "float_to_half" not in x.get("kernel_name", "")
        and "offline_weight_to_half" not in x.get("kernel_name", "")
    ]
    if not filtered:
        filtered = launches

    if aggregate != "sum":
        return filtered[-1]

    # Sum cycles and Tensor Core instructions across all kernels in 1 forward pass,
    # and compute cycle-weighted averages for pipe utilization percentages.
    tot_cyc_max = 0.0
    tot_cyc_avg = 0.0
    tot_tc_insts = 0.0
    w_fma = 0.0
    w_alu = 0.0
    w_tc = 0.0
    w_dram = 0.0
    for item in filtered:
        m = item["metrics"]
        cmax = float(m.get("sm__cycles_elapsed.max") or 0.0)
        cavg = float(m.get("sm__cycles_elapsed.avg") or 0.0)
        tot_cyc_max += cmax
        tot_cyc_avg += cavg
        tot_tc_insts += float(m.get("smsp__inst_executed_pipe_tensor.sum") or 0.0)
        w_fma += cmax * float(
            m.get("sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed") or 0.0
        )
        w_alu += cmax * float(
            m.get("sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed") or 0.0
        )
        w_tc += cmax * float(
            m.get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed")
            or 0.0
        )
        w_dram += cmax * float(
            m.get("dram__throughput.avg.pct_of_peak_sustained_elapsed") or 0.0
        )
    denom = tot_cyc_max if tot_cyc_max > 0.0 else 1.0
    return {
        "kernel_name": f"sum({len(filtered)} kernels)",
        "metrics": {
            "sm__cycles_elapsed.max": tot_cyc_max,
            "sm__cycles_elapsed.avg": tot_cyc_avg,
            "smsp__inst_executed_pipe_tensor.sum": tot_tc_insts,
            "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed": w_fma / denom,
            "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed": w_alu / denom,
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": w_tc / denom,
            "dram__throughput.avg.pct_of_peak_sustained_elapsed": w_dram / denom,
        },
    }


def compile_case(
    case: dict[str, Any],
    build_dir: Path,
    arch: str,
    log_dir: Path,
    env: dict[str, str],
) -> Path:
    cid = case["id"]
    ref_c = (ROOT / case["ref_c_src"]) if case.get("ref_c_src") else None
    cu_src = ROOT / case["cu_src"]
    nvcc_bin = resolve_tool("nvcc", env)
    if not nvcc_bin:
        raise RuntimeError("nvcc not found in PATH")

    if IS_WIN:
        cl_bin = resolve_tool("cl", env)
        if not cl_bin:
            raise RuntimeError("MSVC cl.exe not found in PATH / vcvars64")
        ref_obj = build_dir / f"{cid}_ref.obj"
        bin_path = build_dir / f"{cid}.exe"

        extra_objs: list[str] = []
        if ref_c is not None:
            ref_flags = [
                f"/D{f[2:]}" if f.startswith("-D") else f
                for f in case.get("ref_c_flags", [])
            ]
            ref_cmd = [
                cl_bin,
                "/nologo",
                "/O2",
                "/TC",
                "/utf-8",
                *ref_flags,
                "/c",
                str(ref_c),
                f"/Fo{ref_obj}",
            ]
            p1 = run_cmd(ref_cmd, timeout=120, env=env)
            (log_dir / f"build_{cid}_ref.log").write_text(
                "$ " + " ".join(ref_cmd) + "\n" + p1.stdout, encoding="utf-8"
            )
            if p1.returncode != 0:
                raise RuntimeError(f"cl.exe failed for {cid}:\n{p1.stdout}")
            extra_objs.append(str(ref_obj))

        win_libs = [
            lib for lib in case.get("nvcc_libs", []) if lib != "-lm"
        ]
        nvcc_cmd = [
            nvcc_bin,
            "-O3",
            "-std=c++17",
            f"-arch={arch}",
            "-Xcompiler",
            "/utf-8",
            str(cu_src),
            *extra_objs,
            *win_libs,
            "-o",
            str(bin_path),
        ]
    else:
        ref_obj = build_dir / f"{cid}_ref.o"
        bin_path = build_dir / cid
        extra_objs = []
        if ref_c is not None:
            ref_cmd = [
                "gcc",
                "-O2",
                "-std=c11",
                *case.get("ref_c_flags", []),
                "-c",
                str(ref_c),
                "-o",
                str(ref_obj),
            ]
            p1 = run_cmd(ref_cmd, timeout=120, env=env)
            (log_dir / f"build_{cid}_ref.log").write_text(
                "$ " + " ".join(ref_cmd) + "\n" + p1.stdout, encoding="utf-8"
            )
            if p1.returncode != 0:
                raise RuntimeError(f"gcc failed for {cid}:\n{p1.stdout}")
            extra_objs.append(str(ref_obj))

        nvcc_cmd = [
            nvcc_bin,
            "-O3",
            "-std=c++17",
            f"-arch={arch}",
            str(cu_src),
            *extra_objs,
            *case.get("nvcc_libs", []),
            "-o",
            str(bin_path),
        ]

    p2 = run_cmd(nvcc_cmd, timeout=300, env=env)
    (log_dir / f"build_{cid}_cu.log").write_text(
        "$ " + " ".join(nvcc_cmd) + "\n" + p2.stdout, encoding="utf-8"
    )
    if p2.returncode != 0:
        raise RuntimeError(f"nvcc failed for {cid}:\n{p2.stdout}")

    return bin_path


def parse_bench_json(stdout: str) -> dict[str, Any]:
    for line in stdout.splitlines():
        if line.startswith("BENCH_JSON: "):
            return json.loads(line[len("BENCH_JSON: ") :])
    raise RuntimeError(f"No BENCH_JSON line found in output:\n{stdout[:800]}")


def generate_summary_md(
    env: dict[str, Any],
    records: list[dict[str, Any]],
    cases_meta: dict[str, dict[str, Any]],
) -> str:
    lines: list[str] = []
    lines.append("# GPU CUDA 基准实测与性能归一化汇总")
    lines.append("")
    lines.append("## 1. 实测环境与硬件拓扑")
    lines.append("")
    lines.append(f"- 运行标识：`{env.get('run_id', '')}`")
    lines.append(f"- 测试时间：`{env.get('timestamp', '')}`")
    lines.append(f"- 源码版本：`{env.get('git_commit', 'unknown')}`")
    lines.append(
        f"- GPU 型号：`{env.get('gpu_name', 'unknown')}`"
        f"（架构 `{env.get('gpu_arch', 'unknown')}`，算力 `{env.get('compute_capability', '')}`）"
    )
    lines.append(
        f"- 物理计算单元：总 SM `{env.get('total_sms', '?')}`；"
        f"每 SM FP32 CUDA Core `{env.get('fp32_cores_per_sm', '?')}` / "
        f"INT32 Core `{env.get('int32_cores_per_sm', '?')}` / "
        f"Tensor Core `{env.get('tensor_cores_per_sm', '?')}`"
    )
    lines.append(
        f"- 驱动 / CUDA：`{env.get('driver_version', 'unknown')}` / "
        f"`{env.get('nvcc_version', 'unknown')}`；编译目标 `{env.get('nvcc_arch', '')}`"
    )
    lines.append(
        f"- Nsight Compute (`ncu`) 状态："
        f"`{'已启用实测硬件周期与管线统计' if env.get('ncu_enabled') else '未启用（' + str(env.get('ncu_reason', '')) + '）'}`"
    )
    lines.append("")
    lines.append("## 2. 全量实测结果表")
    lines.append("")
    lines.append(
        "说明：优先采用 `ncu` 实测 SM 周期（标注 `ncu`）；未启用 `ncu` 时采用 "
        "`kernel_median_us × 实测或标称 SM 频率` 估算周期（标注 `est`）。"
        "`单SM折算cyc/项` = `总周期 × 活跃SM数 / 分母项数`（库黑盒实现无法探针测活跃 SM 时按整卡 SM 折算并标 `*`）。"
    )
    lines.append("")
    lines.append(
        "| 用例 | 精度 | 实现方式 | 档位 | 规模 | 校验 | 活跃SM/总SM | 活跃CUDA核/Tensor核 | 中位耗时(us) | 周期(口径) | cyc/项 | 单SM折算cyc/项 | GFLOP/s | GB/s | TC实证(SASS/NCU) | UPU参考备注 |"
    )
    lines.append("|---|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|")

    for r in records:
        cid = r["case_id"]
        meta = cases_meta.get(cid, {})
        upu_note = meta.get("upu_ref", {}).get("cycles_note", "")

        total_sms = int(r.get("total_sms", 0) or 0)
        active_sms = int(r.get("active_sms", -1))
        if active_sms > 0:
            sm_str = f"{active_sms}/{total_sms}"
            sm_mult = active_sms
            sm_star = ""
        else:
            sm_str = f"lib/{total_sms}"
            sm_mult = total_sms
            sm_star = "*"

        if r.get("suite") == "l1":
            cuda_cores = int(r.get("active_int32_cores", 0))
            core_label = f"{cuda_cores}(INT32)/{r.get('active_tensor_cores', 0)}"
        else:
            cuda_cores = int(r.get("active_fp32_cores", 0))
            core_label = f"{cuda_cores}(FP32)/{r.get('active_tensor_cores', 0)}"

        denom = float(r.get("denom_count", 0) or 0)
        if r.get("ncu_cycles_max") is not None:
            cyc = float(r["ncu_cycles_max"])
            cyc_str = f"{cyc:.1f} (ncu)"
        elif r.get("est_cycles_live") is not None:
            cyc = float(r["est_cycles_live"])
            cyc_str = f"{cyc:.1f} (est-live)"
        else:
            cyc = float(r.get("est_cycles_prop", 0.0))
            cyc_str = f"{cyc:.1f} (est-prop)"

        cyc_per_item = (cyc / denom) if denom > 0 else 0.0
        sm1_cyc_per_item = cyc_per_item * sm_mult if sm_mult > 0 else 0.0

        verify_str = (
            f"{'PASS' if r.get('verify_pass') else 'FAIL'}"
            f" ({r.get('verify_mode', '')}, err={r.get('max_abs_err', 0.0):.2e})"
        )

        tc_parts: list[str] = []
        sass_tc = r.get("sass_tc_insts")
        if sass_tc == "lib_external":
            tc_parts.append("SASS:库外部")
        elif sass_tc is not None:
            tc_parts.append(f"SASS_TC={sass_tc}")
        if r.get("ncu_tc_insts") is not None:
            tc_parts.append(f"NCU_TC={int(round(float(r['ncu_tc_insts'])))}")
        if r.get("ncu_tc_pct") is not None:
            tc_parts.append(f"TC活跃={float(r['ncu_tc_pct']):.1f}%")
        if r.get("ncu_fma_pct") is not None:
            tc_parts.append(f"FMA={float(r['ncu_fma_pct']):.1f}%")
        if r.get("ncu_dram_pct") is not None:
            tc_parts.append(f"DRAM={float(r['ncu_dram_pct']):.1f}%")
        tc_evidence = "; ".join(tc_parts) if tc_parts else "无"

        lines.append(
            f"| {cid} | {r.get('precision', '')} | {r.get('impl', '')} | "
            f"{r.get('tier', '')} | {r.get('shape_desc', '')} | {verify_str} | "
            f"{sm_str} | {core_label} | {float(r.get('kernel_median_us', 0.0)):.2f} | "
            f"{cyc_str} | {cyc_per_item:.6f} | {sm1_cyc_per_item:.4f}{sm_star} | "
            f"{float(r.get('effective_gflops', 0.0)):.2f} | {float(r.get('effective_gbps', 0.0)):.2f} | "
            f"{tc_evidence} | {upu_note} |"
        )

    lines.append("")
    lines.append("## 3. 各用例精度与口径逐项说明")
    lines.append("")
    seen: list[str] = []
    for r in records:
        key = f"{r['case_id']} / {r['impl']} ({r['precision']})"
        if key in seen:
            continue
        seen.append(key)
        lines.append(
            f"- **{key}**：{r.get('notes', '')}。分母按 `{r.get('denom_type', '')}` 计数。"
        )
    lines.append("")
    return "\n".join(lines)


def write_results_csv(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    fieldnames = [
        "case_id",
        "suite",
        "tier",
        "impl",
        "precision",
        "uses_tensor_core_expected",
        "shape_desc",
        "denom_type",
        "denom_count",
        "verify_pass",
        "verify_mode",
        "max_abs_err",
        "max_rel_err",
        "grid_dim",
        "block_dim",
        "active_sms",
        "total_sms",
        "active_fp32_cores",
        "active_int32_cores",
        "active_tensor_cores",
        "kernel_min_us",
        "kernel_median_us",
        "kernel_mean_us",
        "kernel_p95_us",
        "h2d_us",
        "d2h_us",
        "sm_clock_mhz_prop",
        "live_sm_clock_mhz",
        "est_cycles_prop",
        "est_cycles_live",
        "ncu_cycles_max",
        "ncu_cycles_avg",
        "ncu_fma_pct",
        "ncu_alu_pct",
        "ncu_tc_pct",
        "ncu_tc_insts",
        "ncu_dram_pct",
        "sass_tc_insts",
        "effective_gflops",
        "effective_gbps",
        "notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(r)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build, SASS-audit, run, and profile GPU benchmarks on Linux or Windows."
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--cases", default="all", help="Comma-separated case IDs or 'all'")
    parser.add_argument("--tiers", default="smem,full", help="Comma-separated tiers (default: smem,full)")
    parser.add_argument("--impls", default="all", help="Comma-separated impls or 'all'")
    parser.add_argument("--arch", default="auto", help="nvcc -arch value (default: auto)")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--block-size", type=int, default=0, help="Optional blockDim.x override passed to binaries")
    parser.add_argument("--ncu", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--tag", default="nv_run", help="Run folder suffix tag")
    parser.add_argument("--out-root", default=str(ROOT / "GPGPU_Nvidia" / "run" / "log"))
    parser.add_argument("--build-dir", default=str(ROOT / "GPGPU_Nvidia" / "run" / "build"))
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args(argv)

    if resource is not None:
        try:
            _, hard = resource.getrlimit(resource.RLIMIT_STACK)
            resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
        except Exception:
            pass

    build_env = capture_msvc_env()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    all_cases: list[dict[str, Any]] = cfg["cases"]
    cases_meta = {c["id"]: c for c in all_cases}

    wanted_cases = (
        [c["id"] for c in all_cases]
        if args.cases == "all"
        else [x.strip() for x in args.cases.split(",") if x.strip()]
    )
    selected_cases = [cases_meta[cid] for cid in wanted_cases if cid in cases_meta]
    if not selected_cases:
        print(f"ERROR: No matching cases for --cases={args.cases}", file=sys.stderr)
        return 1

    wanted_tiers = [x.strip() for x in args.tiers.split(",") if x.strip()]
    wanted_impls = (
        None
        if args.impls == "all"
        else {x.strip() for x in args.impls.split(",") if x.strip()}
    )

    smi = query_nvidia_smi(args.device)
    arch = resolve_arch(args.arch, smi)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    gpu_slug = slugify(smi.get("gpu_name", "gpu"))
    run_id = f"{gpu_slug}_{ts}_{slugify(args.tag)}"

    run_dir = Path(args.out_root) / run_id
    log_dir = run_dir / "logs"
    build_dir = Path(args.build_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== GPU Benchmark Run: {run_id} ===")
    print(f"GPU: {smi.get('gpu_name')} | arch={arch} | os={platform.system()} | out={run_dir}")

    built_bins: dict[str, Path] = {}
    sass_audits: dict[str, dict[str, Any]] = {}
    sass_lines: list[str] = [f"# SASS Static Audit ({run_id})\n"]

    for case in selected_cases:
        cid = case["id"]
        if args.skip_build:
            bin_path = build_dir / (cid + (".exe" if IS_WIN else ""))
            if not bin_path.is_file():
                raise FileNotFoundError(f"--skip-build set but missing {bin_path}")
        else:
            print(f"[build] {cid} ...", flush=True)
            bin_path = compile_case(case, build_dir, arch, log_dir, build_env)
        built_bins[cid] = bin_path

        audit = audit_binary_sass(bin_path, build_env)
        sass_audits[cid] = audit
        sass_lines.append(
            f"## {cid} ({bin_path.name})\n"
            f"total={audit['total_insts']} fp32={audit['fp32_insts']} "
            f"int32={audit['int32_insts']} sfu={audit['sfu_insts']} "
            f"tc={audit['tc_insts']} err={audit['raw_error'] or 'none'}\n"
        )
        for kname, ks in audit.get("kernels", {}).items():
            sass_lines.append(
                f"  - {kname}: total={ks['total']} fp32={ks['fp32']} "
                f"int32={ks['int32']} sfu={ks['sfu']} tc={ks['tc']}\n"
            )
        sass_lines.append("")

    (run_dir / "sass_audit.txt").write_text("\n".join(sass_lines), encoding="utf-8")

    ncu_enabled = False
    ncu_reason = "disabled by --ncu off"
    if args.ncu != "off":
        first_bin = built_bins[selected_cases[0]["id"]]
        ok, reason = probe_ncu_permission(first_bin, args.device, build_env)
        ncu_enabled = ok
        ncu_reason = reason
        print(f"[ncu probe] enabled={ncu_enabled} ({ncu_reason})", flush=True)
        if args.ncu == "on" and not ncu_enabled:
            print(f"ERROR: --ncu on requested but unavailable: {ncu_reason}", file=sys.stderr)
            return 2

    records: list[dict[str, Any]] = []
    any_fail = False

    for case in selected_cases:
        cid = case["id"]
        bin_path = built_bins[cid]
        case_impls = case.get("impls", ["cuda_core"])
        if wanted_impls is not None:
            case_impls = [x for x in case_impls if x in wanted_impls]

        for impl in case_impls:
            for tier in wanted_tiers:
                if impl.startswith("cublas") and tier == "smem":
                    continue
                if tier not in case.get("tiers", {}):
                    continue
                tier_args = list(case["tiers"][tier])
                if args.block_size > 0:
                    tier_args.extend(["--block-size", str(args.block_size)])
                cmd = [
                    str(bin_path),
                    "--device",
                    str(args.device),
                    "--impl",
                    impl,
                    *tier_args,
                    "--warmup",
                    str(args.warmup),
                    "--iters",
                    str(args.iters),
                    "--verify",
                    "1",
                ]
                print(f"[run] {cid} impl={impl} tier={tier} ...", flush=True)
                clk_before = query_live_sm_clock(args.device)
                proc = run_cmd(cmd, timeout=600, env=build_env)
                clk_after = query_live_sm_clock(args.device)

                run_log = log_dir / f"run_{cid}_{impl}_{tier}.log"
                run_log.write_text(
                    "$ " + " ".join(cmd) + "\n" + proc.stdout, encoding="utf-8"
                )
                if proc.returncode == 4:
                    print(f"  [skip] {proc.stdout.strip()}", flush=True)
                    continue
                if proc.returncode not in (0, 3):
                    print(
                        f"  [error] rc={proc.returncode}: {proc.stdout.strip()[:300]}",
                        flush=True,
                    )
                    any_fail = True
                    continue

                rec = parse_bench_json(proc.stdout)
                if not rec.get("verify_pass"):
                    any_fail = True

                live_clk = clk_after or clk_before
                rec["live_sm_clock_mhz"] = live_clk
                if live_clk is not None:
                    rec["est_cycles_live"] = round(
                        float(rec["kernel_median_us"]) * float(live_clk), 2
                    )
                else:
                    rec["est_cycles_live"] = None

                if impl.startswith("cublas_"):
                    rec["sass_tc_insts"] = "lib_external"
                else:
                    rec["sass_tc_insts"] = sass_audits[cid]["tc_insts"]

                rec["ncu_cycles_max"] = None
                rec["ncu_cycles_avg"] = None
                rec["ncu_fma_pct"] = None
                rec["ncu_alu_pct"] = None
                rec["ncu_tc_pct"] = None
                rec["ncu_tc_insts"] = None
                rec["ncu_dram_pct"] = None
                if ncu_enabled and (args.ncu == "on" or not (tier == "smem" and float(rec.get("smem_hw_cycles") or 0.0) > 0.0)):
                    ncu_log = log_dir / f"ncu_{cid}_{impl}_{tier}.csv"
                    ncu_res = run_ncu_for_case(
                        bin_path,
                        ["--impl", impl, *tier_args],
                        args.device,
                        ncu_log,
                        build_env,
                        aggregate=case.get("ncu_aggregate", "last"),
                    )
                    if ncu_res:
                        m = ncu_res["metrics"]
                        rec["ncu_kernel_name"] = ncu_res.get("kernel_name", "")
                        rec["ncu_cycles_max"] = m.get("sm__cycles_elapsed.max")
                        rec["ncu_cycles_avg"] = m.get("sm__cycles_elapsed.avg")
                        rec["ncu_fma_pct"] = m.get(
                            "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed"
                        )
                        rec["ncu_alu_pct"] = m.get(
                            "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed"
                        )
                        rec["ncu_tc_pct"] = m.get(
                            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
                        )
                        rec["ncu_tc_insts"] = m.get(
                            "smsp__inst_executed_pipe_tensor.sum"
                        )
                        rec["ncu_dram_pct"] = m.get(
                            "dram__throughput.avg.pct_of_peak_sustained_elapsed"
                        )

                records.append(rec)
                print(
                    f"  -> verify={'PASS' if rec['verify_pass'] else 'FAIL'} "
                    f"median={rec['kernel_median_us']:.2f}us "
                    f"active_sm={rec['active_sms']}/{rec['total_sms']} "
                    f"ncu_cyc={rec['ncu_cycles_max']} "
                    f"GFLOP/s={rec['effective_gflops']:.2f} GB/s={rec['effective_gbps']:.2f}",
                    flush=True,
                )

    env_meta: dict[str, Any] = {
        "run_id": run_id,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "hostname": platform.node(),
        "os": platform.platform(),
        "git_commit": detect_git_commit(),
        "device_id": args.device,
        "gpu_name": records[0]["gpu_name"] if records else smi.get("gpu_name"),
        "gpu_arch": records[0]["gpu_arch"] if records else "unknown",
        "compute_capability": (
            records[0]["compute_capability"] if records else smi.get("compute_cap")
        ),
        "total_sms": records[0]["total_sms"] if records else None,
        "fp32_cores_per_sm": records[0]["fp32_cores_per_sm"] if records else None,
        "int32_cores_per_sm": records[0]["int32_cores_per_sm"] if records else None,
        "tensor_cores_per_sm": records[0]["tensor_cores_per_sm"] if records else None,
        "driver_version": smi.get("driver_version"),
        "nvcc_version": query_nvcc_version(build_env),
        "nvcc_arch": arch,
        "ncu_enabled": ncu_enabled,
        "ncu_reason": ncu_reason,
    }

    (run_dir / "env.json").write_text(
        json.dumps(env_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "results.json").write_text(
        json.dumps({"env": env_meta, "records": records}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    write_results_csv(run_dir / "results.csv", records)
    summary_md = generate_summary_md(env_meta, records, cases_meta)
    (run_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    # Write per-case structured logs under run_dir/cases/<case_id>.log
    cases_log_dir = run_dir / "cases"
    cases_log_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        grouped.setdefault(rec["case_id"], []).append(rec)
    for cid, recs in grouped.items():
        clines = [
            f"case: {cid}",
            f"suite: {recs[0].get('suite', '')}",
            f"device: {env_meta.get('gpu_name', '')} ({env_meta.get('nvcc_arch', '')})",
            f"toolchain: {env_meta.get('nvcc_version', '')}",
            "",
        ]
        for r in recs:
            st = "PASS" if r.get("verify_pass") else f"FAIL(err={r.get('max_abs_err')})"
            clines.extend([
                f"[{r.get('tier')} | {r.get('impl')} | {r.get('precision')}] {st}",
                f"  shape={r.get('shape_desc')}  grid={r.get('grid_dim')}  block={r.get('block_dim')}  active_sm={r.get('active_sms')}/{r.get('total_sms')}",
                f"  median_us={r.get('kernel_median_us')}  smem_hw_cycles={r.get('smem_hw_cycles')}  ncu_cycles_max={r.get('ncu_cycles_max')}",
                f"  gflops={r.get('effective_gflops')}  gbps={r.get('effective_gbps')}  sass_tc={r.get('sass_tc_insts')}  ncu_dram_pct={r.get('ncu_dram_pct')}",
                f"  max_abs_err={r.get('max_abs_err')}  notes={r.get('notes', '')}",
                "",
            ])
        (cases_log_dir / f"{cid}.log").write_text("\n".join(clines), encoding="utf-8", newline="\n")

    print(f"\n=== Done: {run_dir} ===")
    print(f"RUN_ID: {run_id}")
    print(f"Summary: {run_dir / 'summary.md'}")
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
