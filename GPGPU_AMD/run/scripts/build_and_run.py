#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AMD GPU (HIP / ROCm) benchmark builder, static ISA WMMA auditor, and runner.
Uses independent HIP kernels and compatibility headers under GPGPU_AMD/src/
with shared C reference verification under ref_c/.

Outputs results.json, results.csv, env.json, isa_audit.txt, and per-case logs under:
  GPGPU_AMD/run/log/<run_id>/ (configurable via --out-root)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
AMD_DIR = ROOT / "GPGPU_AMD"
CASES_JSON = ROOT / "ref_c" / "cases.json"
RUNS_OUT = AMD_DIR / "run" / "log"
IS_WIN = os.name == "nt"

# Map NVIDIA impl names used in unified kernels to explicit AMD route names
AMD_IMPL_MAP = {
    "cuda_core": "hip_core",
    "cuda_core_batch": "hip_core_batch",
    "cublas_fp32": "hipblas_fp32",
    "cublas_fp16_tc": "hipblas_fp16_wmma",
}


def _find_rocm_root() -> Path | None:
    cands = [
        Path(os.environ.get("ROCM_PATH", "")) if os.environ.get("ROCM_PATH") else None,
        Path(r"C:\rocm_sdk\venv\Lib\site-packages\_rocm_sdk_devel"),
        Path("/opt/rocm"),
    ]
    rocm_sdk_exe = Path(r"C:\rocm_sdk\venv\Scripts\rocm-sdk.exe")
    if rocm_sdk_exe.is_file():
        p = subprocess.run([str(rocm_sdk_exe), "path", "--root"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        if p.returncode == 0 and p.stdout.strip():
            cands.insert(0, Path(p.stdout.strip()))
    for c in cands:
        if c and c.is_dir() and ((c / "bin" / "hipcc.exe").is_file() or (c / "bin" / "hipcc").is_file()):
            return c
    return None


def _find_vcvars64() -> Path | None:
    if not IS_WIN:
        return None
    for p in [
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"),
    ]:
        if p.is_file():
            return p
    return None


def _load_vcvars_env(vcvars: Path) -> dict[str, str]:
    cmd = f'call "{vcvars}" >nul && set'
    p = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"vcvars64 failed:\n{p.stdout}")
    env = dict(os.environ)
    for line in p.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k] = v
    return env


def _friendly_impl_label(case_id: str, amd_impl: str, prec: str) -> str:
    p = prec.upper()
    if amd_impl == "hip_core":
        if case_id in ("l1_branch2", "l1_branch3", "l1_dep"):
            return f"{p} 手写单序列"
        return f"{p} 手写HIP"
    if amd_impl == "hip_core_batch":
        return f"{p} 手写多Batch"
    if amd_impl == "hipblas_fp32":
        return "FP32 hipBLAS(纯FP32)"
    if amd_impl == "hipblas_fp16_wmma":
        if case_id == "ah28_mla":
            return "FP16投影WMMA+FP32其他"
        return "FP16输入/FP32累加(WMMA)"
    return f"{p} {amd_impl}"


def _audit_isa_wmma(
    clangxx: Path,
    rocm_root: Path,
    dev_lib_dir: Path,
    arch: str,
    hip_src: Path,
    asm_out: Path,
    env: dict[str, str],
) -> int | None:
    cmd = [
        str(clangxx),
        "-x", "hip",
        "--cuda-device-only",
        "-O3",
        f"--offload-arch={arch}",
        f"--rocm-path={rocm_root}",
        f"--rocm-device-lib-path={dev_lib_dir}",
        f"-I{AMD_DIR / 'src'}",
        f"-I{rocm_root / 'include'}",
        "-S",
        str(hip_src),
        "-o", str(asm_out),
    ]
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    if p.returncode != 0 or not asm_out.is_file():
        return None
    text = asm_out.read_text(encoding="utf-8", errors="replace")
    return len(re.findall(r"\bv_(?:wmma|mfma)_", text, re.I))


def _stage_hip_source(src_cu: Path, staged_hip: Path) -> None:
    """Create a staged .hip file pointing #include to GPGPU_AMD/src/gpu_bench.cuh."""
    txt = src_cu.read_text(encoding="utf-8", errors="replace")
    txt = txt.replace('#include "../common/gpu_bench.cuh"', '#include "gpu_bench.cuh"')
    staged_hip.write_text(txt, encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and run independent AMD GPU HIP benchmarks.")
    parser.add_argument("--arch", default="gfx1200")
    parser.add_argument("--tag", default="amd_run")
    parser.add_argument("--cases", default="all")
    parser.add_argument("--tiers", default="smem,full")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--out-root", default=str(RUNS_OUT))
    parser.add_argument("--block-size", type=int, default=0, help="Optional blockDim.x override")
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()

    rocm_root = _find_rocm_root()
    vcvars = _find_vcvars64()
    if not rocm_root:
        print("ERROR: ROCm/HIP SDK not found.", file=sys.stderr)
        return 2

    clangxx = rocm_root / "lib" / "llvm" / "bin" / ("clang++.exe" if IS_WIN else "clang++")
    clang = rocm_root / "lib" / "llvm" / "bin" / ("clang.exe" if IS_WIN else "clang")
    dev_lib_dir = rocm_root / "lib" / "llvm" / "amdgcn" / "bitcode"

    if args.probe_only:
        print(json.dumps({
            "rocm_root": str(rocm_root),
            "clangxx": str(clangxx),
            "vcvars64": str(vcvars) if vcvars else None,
        }, indent=2))
        return 0

    env = _load_vcvars_env(vcvars) if vcvars else dict(os.environ)
    env["ROCM_PATH"] = str(rocm_root)
    env["HIP_PATH"] = str(rocm_root)
    extra_paths = [str(rocm_root / "bin"), str(rocm_root / "lib" / "llvm" / "bin")]
    for sib in sorted(rocm_root.parent.glob("_rocm_sdk*")):
        sbin = sib / "bin"
        if sbin.is_dir() and str(sbin) not in extra_paths:
            extra_paths.append(str(sbin))
    existing_path = ""
    for k in list(env.keys()):
        if k.upper() == "PATH":
            existing_path = env.pop(k)
    env["PATH"] = os.pathsep.join(extra_paths + ([existing_path] if existing_path else []))

    cases_cfg = json.loads(CASES_JSON.read_text(encoding="utf-8")).get("cases", [])

    manifest_commit = "unknown"
    if shutil.which("git") and (ROOT / ".git").exists():
        gp = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        if gp.returncode == 0 and gp.stdout.strip():
            manifest_commit = gp.stdout.strip()

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"amd_rx_9060_xt_{ts}_{args.tag}"
    out_dir = Path(args.out_root) / run_id
    build_dir = AMD_DIR / "run" / "build"
    out_dir.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    raw_cases = (args.cases or "").strip()
    case_filter = (
        {x.strip() for x in raw_cases.split(",") if x.strip()}
        if (raw_cases and raw_cases.lower() != "all")
        else None
    )
    tier_list = [x.strip() for x in args.tiers.split(",") if x.strip()]

    hip_lib = rocm_root / "lib" / "amdhip64.lib"
    if IS_WIN and not hip_lib.is_file():
        cands = sorted((rocm_root / "lib").glob("amdhip64*.lib"))
        if cands:
            hip_lib = cands[-1]

    records: list[dict[str, Any]] = []
    isa_lines: list[str] = []
    failures: list[str] = []
    gpu_name = "AMD Radeon RX 9060 XT"
    gcn_arch = args.arch
    total_cus = 32

    for c in cases_cfg:
        cid = c["id"]
        if case_filter and cid not in case_filter:
            continue

        hip_rel = c.get("hip_src") or (c.get("backends", {}).get("gpu_amd", {}) or {}).get("src")
        if not hip_rel:
            msg = f"Missing hip_src for {cid}"
            print("[FAIL]", msg)
            failures.append(msg)
            continue
        staged_hip = ROOT / hip_rel
        if not staged_hip.is_file():
            msg = f"HIP source not found ({cid}): {staged_hip}"
            print("[FAIL]", msg)
            failures.append(msg)
            continue

        ref_objs: list[str] = []
        if c.get("ref_c_src"):
            ref_c = ROOT / c["ref_c_src"]
            ref_obj = build_dir / f"{cid}_ref.obj"
            c_cmd = [str(clang), "-O2", *c.get("ref_c_flags", []), "-c", str(ref_c), "-o", str(ref_obj)]
            rc = subprocess.run(c_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if rc.returncode != 0:
                msg = f"C compile failed ({cid}): {rc.stdout[-400:]}"
                print("[FAIL]", msg)
                failures.append(msg)
                continue
            ref_objs.append(str(ref_obj))

        exe_path = build_dir / (f"{cid}.exe" if IS_WIN else cid)
        uses_blas = any("cublas" in lib.lower() for lib in c.get("nvcc_libs", []))
        hip_cmd = [
            str(clangxx),
            "-O3",
            f"--offload-arch={args.arch}",
            f"--rocm-path={rocm_root}",
            f"--rocm-device-lib-path={dev_lib_dir}",
            f"-I{AMD_DIR / 'src'}",
            f"-I{rocm_root / 'include'}",
            f"-L{rocm_root / 'lib'}",
            "-x", "hip",
            str(staged_hip),
            "-x", "none",
            *ref_objs,
            "-o", str(exe_path),
        ]
        if IS_WIN:
            hip_cmd.append(str(hip_lib))
            if uses_blas:
                hip_cmd.append(str(rocm_root / "lib" / "hipblas.lib"))
                hip_cmd.append(str(rocm_root / "lib" / "rocblas.lib"))
        else:
            if uses_blas:
                hip_cmd.extend(["-lhipblas", "-lrocblas"])

        rc = subprocess.run(hip_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if rc.returncode != 0:
            msg = f"HIP compile failed ({cid}): {rc.stdout[-600:]}"
            print("[FAIL]", msg)
            failures.append(msg)
            continue

        asm_path = build_dir / f"{cid}_{args.arch}.s"
        wmma_cnt = _audit_isa_wmma(clangxx, rocm_root, dev_lib_dir, args.arch, staged_hip, asm_path, env)
        isa_lines.append(f"{cid}: static_wmma_insts={wmma_cnt}")

        work_unit = c.get("work_unit", "item")
        work_src = c.get("gpu_work_from", "denom")

        for nv_impl in c.get("impls", []):
            if nv_impl == "cublas_tf32":
                # RDNA 4 (gfx1200) does not implement NVIDIA proprietary TF32 Tensor Core
                continue
            amd_impl = AMD_IMPL_MAP.get(nv_impl, nv_impl)
            for tier in tier_list:
                if nv_impl.startswith("cublas") and tier in ("sm1", "smem"):
                    continue
                if tier not in c.get("tiers", {}):
                    continue
                extra_tier_args = list(c["tiers"][tier])
                if args.block_size > 0:
                    extra_tier_args.extend(["--block-size", str(args.block_size)])
                run_cmd = [
                    str(exe_path),
                    "--impl", nv_impl,
                    *extra_tier_args,
                    "--warmup", str(args.warmup),
                    "--iters", str(args.iters),
                    "--json",
                ]
                rp = subprocess.run(run_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if rp.returncode != 0:
                    msg = f"Run failed ({cid} {amd_impl} {tier}, rc={rp.returncode}): {rp.stdout[-400:]}"
                    print("[FAIL]", msg)
                    failures.append(msg)
                    continue

                parsed = None
                for line in rp.stdout.splitlines():
                    if line.startswith("BENCH_JSON:"):
                        parsed = json.loads(line[len("BENCH_JSON:"):].strip())
                        break
                if not parsed:
                    msg = f"Missing BENCH_JSON ({cid} {amd_impl} {tier})"
                    print("[FAIL]", msg)
                    failures.append(msg)
                    continue

                gpu_name = parsed.get("gpu_name", gpu_name)
                gcn_arch = parsed.get("gcn_arch", gcn_arch)
                total_cus = int(parsed.get("total_sms", total_cus))
                active_cus_raw = int(parsed.get("active_sms", -1))
                # RDNA 3/4 (gfx11/gfx12) schedules each workgroup onto a WGP (2 CUs = 128 SPs)
                is_wgp_arch = gcn_arch.startswith(("gfx11", "gfx12"))
                if active_cus_raw > 0:
                    active_cus = max(2, active_cus_raw) if (is_wgp_arch and active_cus_raw == 1) else active_cus_raw
                else:
                    active_cus = total_cus
                is_upper = (active_cus_raw <= 0) or (active_cus >= total_cus)

                work_count = (
                    float(parsed.get("flops", 0.0)) / 2.0
                    if work_src == "flops_div_2"
                    else float(parsed.get("denom_count", 0.0))
                )
                smem_cyc = float(parsed.get("smem_hw_cycles", 0.0) or 0.0)
                hw_cyc = float(parsed.get("hw_cycles_median", 0.0) or 0.0)
                if tier == "smem" and smem_cyc > 0.0:
                    cyc_total = smem_cyc
                    cyc_src = "smem-clk64"
                elif hw_cyc > 0.0:
                    cyc_total = hw_cyc
                    cyc_src = "hw-sclk"
                else:
                    cyc_total = float(parsed.get("est_cycles_prop", 0.0))
                    cyc_src = "est-prop"
                cyc_per_w = (cyc_total / work_count) if work_count > 0 else 0.0

                active_cores = active_cus * 64
                core_kind = "SP"
                uses_mat = bool(parsed.get("uses_tensor_core_expected"))
                mat_units = int(parsed.get("active_tensor_cores", 0)) if uses_mat else 0
                gbps = float(parsed.get("effective_gbps", 0.0))
                gflops = float(parsed.get("effective_gflops", 0.0))
                live_clk = float(parsed.get("live_shader_mhz", 0.0) or 0.0)
                clk = live_clk if live_clk > 0.0 else float(parsed.get("sm_clock_mhz_prop", 2740.0))

                out_tier = "cu1" if tier == "sm1" else tier
                clk_tag = f"live={clk:.0f}MHz" if live_clk > 0.0 else f"prop={clk:.0f}MHz"
                ev = f"ISA_WMMA={'lib_external' if nv_impl.startswith('cublas') else wmma_cnt}; {clk_tag}"
                if gbps >= 10.0:
                    ev += f"; BW={gbps:.0f}GB/s"
                if gflops >= 100.0:
                    ev += f"; {gflops/1000.0:.2f}TF/s"

                if uses_mat:
                    status_sum = f"WMMA矩阵库 ({gflops/1000.0:.1f}TF/s)" if gflops >= 1000.0 else f"WMMA矩阵库 ({gbps:.0f}GB/s)"
                elif gbps >= 200.0:
                    status_sum = f"纯SP核，显存受限 ({gbps:.0f}GB/s)"
                elif gflops >= 1000.0:
                    status_sum = f"纯SP核，算力主导 ({gflops/1000.0:.2f}TF/s)"
                else:
                    status_sum = f"纯SP核 (WMMA=0, {gbps:.0f}GB/s)"

                records.append({
                    "case_id": cid,
                    "suite": c["suite"],
                    "arch_id": "gpu_amd",
                    "impl": amd_impl,
                    "impl_label": _friendly_impl_label(cid, amd_impl, parsed.get("precision", "")),
                    "tier": out_tier,
                    "precision": parsed.get("precision", ""),
                    "work_unit": work_unit,
                    "work_count": work_count,
                    "pass": bool(parsed.get("verify_pass", False)),
                    "max_abs_err": float(parsed.get("max_abs_err", 0.0)),
                    "cycles_total": cyc_total,
                    "cycles_source": cyc_src,
                    "cycles_per_work": cyc_per_w,
                    "elapsed_ms": float(parsed.get("kernel_median_us", 0.0)) / 1000.0,
                    "active_compute_units": active_cus,
                    "total_compute_units": total_cus,
                    "compute_unit_kind": "CU",
                    "active_core_count": active_cores,
                    "active_core_kind": core_kind,
                    "active_matrix_units": mat_units,
                    "matrix_unit_kind": "AI/WMMA",
                    "uses_matrix_unit": uses_mat,
                    "core_count_is_upper_bound": is_upper,
                    "grid_dim": str(parsed.get("grid_dim", "") or ""),
                    "block_dim": str(parsed.get("block_dim", "") or ""),
                    "warp_size": 32,
                    "pipeline_evidence": ev,
                    "status_summary": status_sum,
                    "power_watts": None,
                    "energy_mj": None,
                })
                chk = "PASS" if parsed.get("verify_pass") else "FAIL"
                print(
                    f"[{chk}] {cid:20s} {amd_impl:18s} {out_tier:4s} -> "
                    f"{cyc_per_w:.6f} cyc/{work_unit} ({parsed['kernel_median_us']/1000.0:.3f} ms, {gbps:.1f} GB/s)"
                )

    env_meta = {
        "run_id": run_id,
        "arch_id": "gpu_amd",
        "device_name": gpu_name,
        "device_arch": f"RDNA 4 / {gcn_arch}",
        "hostname": platform.node(),
        "os": platform.platform(),
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": manifest_commit,
        "toolchain": f"ROCm 7.14.0 ({gcn_arch}), hipBLAS/rocBLAS",
        "total_compute_units": total_cus,
        "compute_unit_kind": "CU",
        "power_supported": False,
        "notes": "All-79 independent HIP/hipBLAS run; HW_REG_SHADER_CYCLES (clock64) hardware elapsed cycles (hw-clk64) with empty-read baseline subtraction + live shader clock via clock64/wall_clock64; static WMMA audit via clang --cuda-device-only -S",
    }

    (out_dir / "env.json").write_text(json.dumps(env_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "results.json").write_text(
        json.dumps({"schema_version": 2, "env": env_meta, "records": records}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (out_dir / "isa_audit.txt").write_text("\n".join(isa_lines) + "\n", encoding="utf-8", newline="\n")
    if records:
        with (out_dir / "results.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            w.writeheader()
            w.writerows(records)

        # Write per-case structured logs under out_dir/cases/<case_id>.log
        cases_log_dir = out_dir / "cases"
        cases_log_dir.mkdir(parents=True, exist_ok=True)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            grouped.setdefault(rec["case_id"], []).append(rec)
        for cid, recs in grouped.items():
            clines = [
                f"case: {cid}",
                f"suite: {recs[0].get('suite', '')}",
                f"device: {env_meta.get('device_name', '')} ({env_meta.get('device_arch', '')})",
                f"toolchain: {env_meta.get('toolchain', '')}",
                "",
            ]
            for r in recs:
                st = "PASS" if r.get("pass") else f"FAIL(err={r.get('max_abs_err')})"
                clines.extend([
                    f"[{r.get('tier')} | {r.get('impl')} | {r.get('precision')}] {st}",
                    f"  work={r.get('work_count')} {r.get('work_unit')}  grid={r.get('grid_dim')}  block={r.get('block_dim')}  active_cu={r.get('active_compute_units')}/{r.get('total_compute_units')}",
                    f"  elapsed_ms={r.get('elapsed_ms')}  cycles_per_work={r.get('cycles_per_work')}  cycles_source={r.get('cycles_source')}",
                    f"  evidence={r.get('pipeline_evidence')}  max_abs_err={r.get('max_abs_err')}",
                    "",
                ])
            (cases_log_dir / f"{cid}.log").write_text("\n".join(clines), encoding="utf-8", newline="\n")

    print(f"RUN_ID={run_id}")
    print(f"Finished AMD GPU run: {len(records)} records, failures={len(failures)} -> {out_dir}")
    if failures:
        for fm in failures:
            print("  FAILURE:", fm)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
