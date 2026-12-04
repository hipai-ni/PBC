#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Remote compiler, strict RoCC auditor, and parallel Verilator runner executed on s202.

Hardening guarantees:
  1. Compiles with strict IEEE-754 flags (strips -ffast-math and appends -fno-fast-math -fno-finite-math-only).
  2. Enforces RoCC audit gate: objdump failure, scalar with rocc_total > 0, or rocc with rocc_non_flush == 0
     all fail with status=AUDIT_FAIL and block PASS/BUILT.
  3. Enforces complete simulation PASS validation: exit code, report markers, CASE_ID, MODE, WORK_UNIT,
     WORK_COUNT, CYCLES > 0, E2E_CYCLES >= CYCLES, INSTRET > 0, E2E_INSTRET >= INSTRET,
     MISMATCH == 0, NAN_OR_INF == 0, MAX_ABS_ERR_E6 >= 0, and RoCC gate.
  4. Isolates unexpected per-job exceptions so remaining jobs still complete and persist remote_results.json.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROCC_FUNCT7_NAMES = {
    0: "k_CONFIG",
    1: "k_MVIN2",
    2: "k_MVIN",
    3: "k_MVOUT",
    4: "k_COMPUTE_PRELOADED",
    5: "k_COMPUTE_ACCUMULATE",
    6: "k_PRELOAD",
    7: "k_FLUSH",
    8: "k_LOOP_WS",
    9: "k_LOOP_WS_CONFIG_BOUNDS",
    10: "k_LOOP_WS_CONFIG_ADDRS_AB",
    11: "k_LOOP_WS_CONFIG_ADDRS_DC",
    12: "k_LOOP_WS_CONFIG_STRIDES_AB",
    13: "k_LOOP_WS_CONFIG_STRIDES_DC",
    14: "k_MVIN3",
    15: "k_LOOP_CONV_WS",
    16: "k_LOOP_CONV_WS_CONFIG_1",
    17: "k_LOOP_CONV_WS_CONFIG_2",
    18: "k_LOOP_CONV_WS_CONFIG_3",
    19: "k_LOOP_CONV_WS_CONFIG_4",
    20: "k_LOOP_CONV_WS_CONFIG_5",
    21: "k_LOOP_CONV_WS_CONFIG_6",
    126: "k_COUNTER",
}

INSN_LINE_RE = re.compile(r"^\s*[0-9a-fA-F]+:\s+([0-9a-fA-F]{8})\s+(.*)$")
FP32_FMA_RE = re.compile(r"\b(?:fn?madd|fn?msub)\.s\b")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_kit_env(kit_root: str) -> dict[str, str]:
    env_sh = Path(kit_root) / "env.sh"
    if not env_sh.is_file():
        raise FileNotFoundError(f"env.sh not found: {env_sh}")
    cmd = (
        f"source {shlex.quote(str(env_sh))} && "
        "python3 -c 'import json, os; keys = ["
        "\"GEMMINI_KIT_ROOT\",\"GEMMINI_INCLUDE\",\"GEMMINI_LIB\","
        "\"GEMMINI_SPECS\",\"GEMMINI_SIM\",\"RISCV_GCC\","
        "\"GEMMINI_CFLAGS\",\"GEMMINI_LDFLAGS\"]; "
        "print(json.dumps({k: os.environ.get(k, \"\") for k in keys}))'"
    )
    proc = subprocess.run(
        ["bash", "-lc", cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def sanitize_ieee754_cflags(raw_cflags: list[str]) -> list[str]:
    """Strip -ffast-math / -ffinite-math-only and enforce strict IEEE-754 without FP FMA contraction."""
    blocked = {"-ffast-math", "-Ofast", "-ffinite-math-only", "-funsafe-math-optimizations", "-ffp-contract=fast"}
    cleaned = [tok for tok in raw_cflags if tok not in blocked]
    for flag in ("-fno-fast-math", "-fno-finite-math-only", "-ffp-contract=off"):
        if flag not in cleaned:
            cleaned.append(flag)
    return cleaned


def audit_rocc_elf(
    objdump_bin: str,
    elf_rel: str,
    out_txt: Path,
    mode: str,
    work_dir: Path,
) -> dict[str, Any]:
    proc = subprocess.run(
        [objdump_bin, "-d", "-j", ".text", elf_rel],
        cwd=str(work_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        out_txt.write_text(f"objdump failed (rc={proc.returncode}):\n{proc.stdout}\n", encoding="utf-8")
        return {
            "audit_ok": False,
            "rocc_gate_ok": False,
            "rocc_gate_reason": f"objdump failed with rc={proc.returncode}",
            "rocc_total": 0,
            "rocc_non_flush": 0,
            "fp32_fma_insns": 0,
            "funct7_counts": {},
        }

    total = 0
    non_flush = 0
    fp32_fma_insns = 0
    funct7_counts: dict[str, int] = {}
    matched_lines: list[str] = []

    for line in proc.stdout.splitlines():
        m = INSN_LINE_RE.match(line)
        if not m:
            continue
        disasm = m.group(2)
        if FP32_FMA_RE.search(disasm):
            fp32_fma_insns += 1
        word = int(m.group(1), 16)
        if (word & 0x7F) != 0x7B:
            continue
        total += 1
        funct7 = (word >> 25) & 0x7F
        fname = ROCC_FUNCT7_NAMES.get(funct7, f"funct7_{funct7}")
        funct7_counts[fname] = funct7_counts.get(fname, 0) + 1
        if funct7 != 7:
            non_flush += 1
        if len(matched_lines) < 64:
            matched_lines.append(f"{line.strip()}  # {fname} (funct7={funct7})")

    rocc_gate_ok = True
    rocc_gate_reason = "OK"
    if mode == "scalar":
        if total != 0:
            rocc_gate_ok = False
            rocc_gate_reason = f"scalar mode must emit 0 RoCC instructions, got total={total}"
    elif mode == "rocc":
        if non_flush <= 0:
            rocc_gate_ok = False
            rocc_gate_reason = f"rocc mode must emit >0 non-flush Gemmini RoCC instructions, got total={total}, non_flush={non_flush}"
    else:
        rocc_gate_ok = False
        rocc_gate_reason = f"unsupported mode '{mode}'"

    summary_lines = [
        f"elf: {Path(elf_rel).name}",
        f"mode: {mode}",
        f"rocc_custom3_total: {total}",
        f"rocc_non_flush: {non_flush}",
        f"fp32_fma_insns: {fp32_fma_insns}",
        f"rocc_gate_ok: {rocc_gate_ok}",
        f"rocc_gate_reason: {rocc_gate_reason}",
        f"funct7_breakdown: {json.dumps(funct7_counts, sort_keys=True)}",
        "",
        "--- sample instructions (up to 64) ---",
        *matched_lines,
    ]
    out_txt.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    return {
        "audit_ok": True,
        "rocc_gate_ok": rocc_gate_ok,
        "rocc_gate_reason": rocc_gate_reason,
        "rocc_total": total,
        "rocc_non_flush": non_flush,
        "fp32_fma_insns": fp32_fma_insns,
        "funct7_counts": funct7_counts,
    }


def parse_sim_report(sim_output: str) -> tuple[dict[str, str], bool]:
    parsed: dict[str, str] = {}
    in_block = False
    saw_begin = False
    saw_end = False
    for raw_line in sim_output.splitlines():
        line = raw_line.strip()
        if line == "GEMMINI_REPORT_BEGIN":
            in_block = True
            saw_begin = True
            parsed = {}
            continue
        if line == "GEMMINI_REPORT_END":
            if in_block:
                saw_end = True
            in_block = False
            continue
        if in_block and "=" in line:
            k, v = line.split("=", 1)
            parsed[k.strip()] = v.strip()
    return parsed, (saw_begin and saw_end and not in_block)


def _parse_int(val: str | None) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(val, 10)
    except ValueError:
        return None


def _base_error_record(job: dict[str, Any], status: str, reason: str, build_log: str | None = None) -> dict[str, Any]:
    job_key = f"{job['case_id']}_{job['mode']}"
    return {
        "job_key": job_key,
        "case_id": job["case_id"],
        "suite": job["suite"],
        "mode": job["mode"],
        "expected_work_unit": job["work_unit"],
        "expected_work_count": job["work_count"],
        "timeout_sec": job.get("timeout_sec"),
        "max_cycles": job.get("max_cycles"),
        "build_ok": False,
        "build_rc": -1,
        "build_wall_s": 0.0,
        "elf_path": None,
        "elf_bytes": 0,
        "audit_ok": False,
        "rocc_gate_ok": False,
        "rocc_gate_reason": reason,
        "rocc_total": 0,
        "rocc_non_flush": 0,
        "fp32_fma_insns": 0,
        "funct7_counts": {},
        "build_log": build_log,
        "rocc_log": None,
        "sim_ran": False,
        "sim_rc": None,
        "sim_timed_out": False,
        "sim_wall_s": 0.0,
        "sim_log": None,
        "status": status,
        "fail_reasons": [reason],
    }


def build_one(
    job: dict[str, Any],
    work_dir: Path,
    kit_env: dict[str, str],
    base_cflags: list[str],
    base_ldflags: list[str],
    objdump_bin: str,
) -> dict[str, Any]:
    job_key = f"{job['case_id']}_{job['mode']}"
    build_dir = work_dir / "build"
    logs_dir = work_dir / "logs"
    build_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    gcc = kit_env["RISCV_GCC"]
    common_incs = ["-Icommon", "-Isrc/common"]
    case_cflags = list(job.get("cflags", []))
    if job["work_unit"] == "selftest":
        case_cflags.extend([
            f'-DGEMMINI_CASE_ID={json.dumps(job["case_id"])}',
            f'-DGEMMINI_SELFTEST_SCALE={json.dumps(job["scale_desc"], ensure_ascii=False)}',
        ])
    if job["mode"] == "rocc":
        case_cflags.append("-DGEMMINI_USE_ROCC")

    driver_src_rel = job["src"]
    driver_obj_rel = f"build/{job_key}.driver.o"
    elf_rel = f"build/{job_key}.elf"
    elf_path = work_dir / elf_rel
    build_log = logs_dir / f"{job_key}.build.log"
    rocc_txt = logs_dir / f"{job_key}.rocc.txt"

    log_chunks: list[str] = []
    objs_rel: list[str] = []
    t0 = time.monotonic()

    try:
        # Step 1: compile optional reference C source separately with isolated ref_flags and IEEE-754 flags
        ref_rel = job.get("ref_c_bundled")
        if ref_rel:
            ref_obj_rel = f"build/{job_key}.ref.o"
            ref_cmd = [gcc, *base_cflags, *job.get("ref_flags", []), "-c", ref_rel, "-o", ref_obj_rel]
            log_chunks.append("CMD(ref): " + shlex.join(ref_cmd))
            p_ref = subprocess.run(ref_cmd, cwd=str(work_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="backslashreplace")
            if p_ref.stdout:
                log_chunks.append(p_ref.stdout)
            if p_ref.returncode != 0:
                build_log.write_text("\n".join(log_chunks) + "\n", encoding="utf-8")
                rec = _base_error_record(job, "BUILD_FAIL", f"ref compile failed (rc={p_ref.returncode})", f"logs/{build_log.name}")
                rec["build_rc"] = p_ref.returncode
                rec["build_wall_s"] = round(time.monotonic() - t0, 3)
                print(f"[BUILD FL] {job_key:24s} ref rc={p_ref.returncode}", flush=True)
                return rec
            objs_rel.append(ref_obj_rel)

        # Step 2: compile case driver
        drv_cmd = [gcc, *base_cflags, *common_incs, *case_cflags, "-c", driver_src_rel, "-o", driver_obj_rel]
        log_chunks.append("CMD(drv): " + shlex.join(drv_cmd))
        p_drv = subprocess.run(drv_cmd, cwd=str(work_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p_drv.stdout:
            log_chunks.append(p_drv.stdout)
        if p_drv.returncode != 0:
            build_log.write_text("\n".join(log_chunks) + "\n", encoding="utf-8")
            rec = _base_error_record(job, "BUILD_FAIL", f"driver compile failed (rc={p_drv.returncode})", f"logs/{build_log.name}")
            rec["build_rc"] = p_drv.returncode
            rec["build_wall_s"] = round(time.monotonic() - t0, 3)
            print(f"[BUILD FL] {job_key:24s} drv rc={p_drv.returncode}", flush=True)
            return rec
        objs_rel.append(driver_obj_rel)

        # Step 3: link final baremetal HTIF ELF
        link_cmd = [
            gcc,
            *base_cflags,
            *objs_rel,
            *job.get("ldflags", []),
            *base_ldflags,
            *job.get("libs", []),
            "-o",
            elf_rel,
        ]
        log_chunks.append("CMD(link): " + shlex.join(link_cmd))
        p_link = subprocess.run(link_cmd, cwd=str(work_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p_link.stdout:
            log_chunks.append(p_link.stdout)
        build_log.write_text("\n".join(log_chunks) + "\n", encoding="utf-8")

        if p_link.returncode != 0:
            rec = _base_error_record(job, "BUILD_FAIL", f"link failed (rc={p_link.returncode})", f"logs/{build_log.name}")
            rec["build_rc"] = p_link.returncode
            rec["build_wall_s"] = round(time.monotonic() - t0, 3)
            print(f"[BUILD FL] {job_key:24s} link rc={p_link.returncode}", flush=True)
            return rec

        rocc_info = audit_rocc_elf(objdump_bin, elf_rel, rocc_txt, job["mode"], work_dir)
        wall = round(time.monotonic() - t0, 3)
        fail_reasons: list[str] = []
        status = "BUILT"
        if not rocc_info["rocc_gate_ok"]:
            status = "AUDIT_FAIL"
            fail_reasons.append(f"rocc_audit: {rocc_info['rocc_gate_reason']}")
            print(
                f"[AUDIT FL] {job_key:24s} rocc={rocc_info['rocc_total']}/{rocc_info['rocc_non_flush']} "
                f"reason={rocc_info['rocc_gate_reason']}",
                flush=True,
            )
        else:
            print(
                f"[BUILD OK] {job_key:24s} elf={elf_path.stat().st_size:7d}B "
                f"rocc={rocc_info['rocc_total']:3d} (non_flush={rocc_info['rocc_non_flush']:3d}) wall={wall:.2f}s",
                flush=True,
            )

        return {
            "job_key": job_key,
            "case_id": job["case_id"],
            "suite": job["suite"],
            "mode": job["mode"],
            "expected_work_unit": job["work_unit"],
            "expected_work_count": job["work_count"],
            "timeout_sec": job.get("timeout_sec"),
            "max_cycles": job.get("max_cycles"),
            "build_ok": True,
            "build_rc": 0,
            "build_wall_s": wall,
            "elf_path": elf_rel,
            "elf_bytes": elf_path.stat().st_size,
            "audit_ok": rocc_info["audit_ok"],
            "rocc_gate_ok": rocc_info["rocc_gate_ok"],
            "rocc_gate_reason": rocc_info["rocc_gate_reason"],
            "rocc_total": rocc_info["rocc_total"],
            "rocc_non_flush": rocc_info["rocc_non_flush"],
            "fp32_fma_insns": rocc_info["fp32_fma_insns"],
            "funct7_counts": rocc_info["funct7_counts"],
            "build_log": f"logs/{build_log.name}",
            "rocc_log": f"logs/{rocc_txt.name}",
            "sim_ran": False,
            "sim_rc": None,
            "sim_timed_out": False,
            "sim_wall_s": 0.0,
            "sim_log": None,
            "status": status,
            "fail_reasons": fail_reasons,
        }
    except Exception as exc:
        tb = traceback.format_exc()
        log_chunks.append(f"\n[RUNNER EXCEPTION during build]\n{tb}")
        build_log.write_text("\n".join(log_chunks) + "\n", encoding="utf-8")
        print(f"[BUILD ER] {job_key:24s} exception={exc!r}", flush=True)
        return _base_error_record(job, "RUNNER_ERROR", f"build exception: {exc!r}", f"logs/{build_log.name}")


def simulate_one(
    rec: dict[str, Any],
    work_dir: Path,
    sim_bin: str,
    max_cycles: int,
    timeout_sec: int,
) -> dict[str, Any]:
    job_key = rec["job_key"]
    sim_log = work_dir / "logs" / f"{job_key}.sim.log"
    elf_rel = rec["elf_path"]
    job_max_cycles = int(rec.get("max_cycles") or max_cycles)
    job_timeout = int(rec.get("timeout_sec") or timeout_sec)
    rec["max_cycles"] = job_max_cycles
    rec["timeout_sec"] = job_timeout
    cmd = [sim_bin, elf_rel, f"+max-cycles={job_max_cycles}"]

    print(f"[SIM START] {job_key:24s} (+max-cycles={job_max_cycles}, timeout={job_timeout}s)", flush=True)
    t0 = time.monotonic()
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(work_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=job_timeout,
        )
        rc = proc.returncode
        output = proc.stdout or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = -1
        partial = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        output = partial + f"\n[RUNNER ERROR] Verilator simulation timed out after {job_timeout}s\n"
    except Exception as exc:
        tb = traceback.format_exc()
        wall = round(time.monotonic() - t0, 2)
        sim_log.write_text(f"[RUNNER EXCEPTION during sim]\n{tb}\n", encoding="utf-8")
        rec.update(
            {
                "sim_ran": True,
                "sim_rc": -1,
                "sim_timed_out": False,
                "sim_wall_s": wall,
                "sim_log": f"logs/{sim_log.name}",
                "status": "RUNNER_ERROR",
                "fail_reasons": rec.get("fail_reasons", []) + [f"sim exception: {exc!r}"],
            }
        )
        print(f"[SIM ERR  ] {job_key:24s} exception={exc!r}", flush=True)
        return rec

    wall = round(time.monotonic() - t0, 2)
    sim_log.write_text(output, encoding="utf-8")

    parsed, report_complete = parse_sim_report(output)
    has_pass_marker = "GEMMINI_CASE_PASS" in output
    has_fail_marker = "GEMMINI_CASE_FAIL" in output

    cycles = _parse_int(parsed.get("CYCLES"))
    instret = _parse_int(parsed.get("INSTRET"))
    e2e_cycles = _parse_int(parsed.get("E2E_CYCLES"))
    e2e_instret = _parse_int(parsed.get("E2E_INSTRET"))
    work_count = _parse_int(parsed.get("WORK_COUNT"))
    mismatch = _parse_int(parsed.get("MISMATCH"))
    nan_or_inf = _parse_int(parsed.get("NAN_OR_INF"))
    max_err_e6 = _parse_int(parsed.get("MAX_ABS_ERR_E6"))

    expected_reported_mode = "gemmini_rocc" if rec["mode"] == "rocc" else "rocket_scalar"
    fail_reasons: list[str] = list(rec.get("fail_reasons", []))

    if timed_out:
        fail_reasons.append(f"simulation timed out after {job_timeout}s")
    if rc != 0:
        fail_reasons.append(f"simulator exit code rc={rc}")
    if not rec.get("rocc_gate_ok"):
        fail_reasons.append(f"rocc_gate failed: {rec.get('rocc_gate_reason')}")
    if not report_complete:
        fail_reasons.append("missing or incomplete GEMMINI_REPORT_BEGIN..END block")
    if not has_pass_marker:
        fail_reasons.append("missing GEMMINI_CASE_PASS sentinel")
    if has_fail_marker:
        fail_reasons.append("detected GEMMINI_CASE_FAIL sentinel")
    if parsed.get("STATUS") != "PASS":
        fail_reasons.append(f"STATUS={parsed.get('STATUS')!r} != 'PASS'")
    if parsed.get("CASE_ID") != rec["case_id"]:
        fail_reasons.append(f"CASE_ID={parsed.get('CASE_ID')!r} != {rec['case_id']!r}")
    if parsed.get("MODE") != expected_reported_mode:
        fail_reasons.append(f"MODE={parsed.get('MODE')!r} != {expected_reported_mode!r}")
    if parsed.get("WORK_UNIT") != rec["expected_work_unit"]:
        fail_reasons.append(f"WORK_UNIT={parsed.get('WORK_UNIT')!r} != {rec['expected_work_unit']!r}")
    if work_count is None or work_count != int(rec["expected_work_count"]) or work_count <= 0:
        fail_reasons.append(f"WORK_COUNT={work_count!r} != expected {rec['expected_work_count']}")
    if cycles is None or cycles <= 0:
        fail_reasons.append(f"invalid CYCLES={cycles!r}")
    if instret is None or instret <= 0:
        fail_reasons.append(f"invalid INSTRET={instret!r}")
    if e2e_cycles is None or (cycles is not None and e2e_cycles < cycles):
        fail_reasons.append(f"invalid E2E_CYCLES={e2e_cycles!r} (must be >= CYCLES={cycles!r})")
    if e2e_instret is None or (instret is not None and e2e_instret < instret):
        fail_reasons.append(f"invalid E2E_INSTRET={e2e_instret!r} (must be >= INSTRET={instret!r})")
    if mismatch is None or mismatch != 0:
        fail_reasons.append(f"MISMATCH={mismatch!r} != 0")
    if nan_or_inf is None or nan_or_inf != 0:
        fail_reasons.append(f"NAN_OR_INF={nan_or_inf!r} != 0")
    if max_err_e6 is None or max_err_e6 < 0:
        fail_reasons.append(f"invalid MAX_ABS_ERR_E6={max_err_e6!r}")

    if timed_out:
        status = "TIMEOUT"
    elif not fail_reasons:
        status = "PASS"
    else:
        status = "FAIL"

    whole_selftest = rec["expected_work_unit"] == "selftest"
    kernel_cycles = None if whole_selftest else cycles
    print(
        f"[SIM DONE ] {job_key:24s} status={status:7s} rc={rc} "
        f"kernel={kernel_cycles if kernel_cycles is not None else '-'} "
        f"e2e={e2e_cycles if e2e_cycles is not None else '-'} wall={wall:.1f}s",
        flush=True,
    )
    if fail_reasons:
        print(f"            reasons: {'; '.join(fail_reasons)}", flush=True)

    rec.update(
        {
            "sim_ran": True,
            "sim_rc": rc,
            "sim_timed_out": timed_out,
            "sim_wall_s": wall,
            "sim_log": f"logs/{sim_log.name}",
            "status": status,
            "fail_reasons": fail_reasons,
            "report_complete": report_complete,
            "reported_mode": parsed.get("MODE", ""),
            "scale_desc": parsed.get("SCALE", ""),
            "work_unit": parsed.get("WORK_UNIT", ""),
            "work_count": work_count,
            "cycles": kernel_cycles,
            "instret": None if whole_selftest else instret,
            "e2e_cycles": e2e_cycles,
            "e2e_instret": e2e_instret,
            "mismatch": mismatch,
            "nan_or_inf": None if whole_selftest else nan_or_inf,
            "max_abs_err_e6": None if whole_selftest else max_err_e6,
            "note": parsed.get("NOTE", ""),
        }
    )
    return rec


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: remote_runner.py manifest.json", file=sys.stderr)
        return 2

    manifest_path = Path(sys.argv[1]).resolve()
    work_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    kit_env = load_kit_env(manifest["kit_root"])
    kit_env["RISCV_GCC"] = manifest.get("gcc_bin") or kit_env["RISCV_GCC"]
    sim_bin = manifest.get("sim_bin") or kit_env["GEMMINI_SIM"]
    objdump_bin = manifest.get("objdump_bin") or str(Path(kit_env["RISCV_GCC"]).with_name("riscv64-unknown-elf-objdump"))
    build_only = bool(manifest.get("build_only", False))
    benchmark = bool(manifest.get("benchmark", False)) and not build_only
    jobs = max(1, int(manifest.get("jobs", 8)))
    max_cycles = int(manifest.get("max_cycles", 100000000))
    timeout_sec = int(manifest.get("timeout_sec", 600))

    raw_cflags = shlex.split(kit_env["GEMMINI_CFLAGS"])
    base_cflags = sanitize_ieee754_cflags(raw_cflags)
    base_ldflags = shlex.split(kit_env["GEMMINI_LDFLAGS"])

    print(f"=== Remote Runner on {os.uname().nodename} (run_id={manifest['run_id']}) ===", flush=True)
    print(f"kit_root={manifest['kit_root']} jobs={jobs} build_only={build_only} ieee754_strict=True", flush=True)

    records: list[dict[str, Any]] = []
    benchmark_metadata = {}
    try:
        if benchmark:
            executable = work_dir / sim_bin if "/" in sim_bin else shutil.which(sim_bin)
            if not executable:
                raise FileNotFoundError(f"Simulator executable not found: {sim_bin}")
            try:
                benchmark_metadata["sim_bin_sha256"] = sha256_file(Path(executable))
            except PermissionError:
                print(f"[WARN] Simulator digest unavailable: {sim_bin}", file=sys.stderr)
        for job in manifest["jobs_list"]:
            rec = build_one(job, work_dir, kit_env, base_cflags, base_ldflags, objdump_bin)
            records.append(rec)

        if not build_only:
            to_sim = [r for r in records if r["build_ok"] and r["rocc_gate_ok"]]
            if to_sim:
                # Longest-Processing-Time-first launch order avoids straggler tail while preserving manifest record order
                to_sim_ordered = sorted(to_sim, key=lambda r: int(r.get("expected_work_count", 0)), reverse=True)
                print(f"=== Launching {len(to_sim_ordered)} Verilator simulation(s) with max_workers={jobs} ===", flush=True)
                with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
                    fut_to_rec = {
                        pool.submit(simulate_one, r, work_dir, sim_bin, max_cycles, timeout_sec): r
                        for r in to_sim_ordered
                    }
                    for fut in concurrent.futures.as_completed(fut_to_rec):
                        rec = fut_to_rec[fut]
                        try:
                            fut.result()
                        except Exception as exc:
                            rec["status"] = "RUNNER_ERROR"
                            rec.setdefault("fail_reasons", []).append(f"worker exception: {exc!r}")
                            print(f"[WORKER ER] {rec['job_key']} exception={exc!r}", flush=True)
    finally:
        if benchmark:
            for job, record in zip(manifest["jobs_list"], records):
                record["cflags"] = job.get("cflags", [])
                if record.get("sim_log"):
                    record["log_sha256"] = sha256_file(work_dir / record["sim_log"])
        out_payload = {
            "schema_version": 2,
            "run_id": manifest["run_id"],
            "hostname": os.uname().nodename,
            "build_only": build_only,
            "jobs": jobs,
            "max_cycles": max_cycles,
            "timeout_sec": timeout_sec,
            "effective_cflags": base_cflags,
            "effective_ldflags": base_ldflags,
            "sim_bin": sim_bin,
            "objdump_bin": objdump_bin,
            "kit_env": kit_env,
            "records": records,
            **benchmark_metadata,
        }
        (work_dir / "remote_results.json").write_text(
            json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    expected_ok = "BUILT" if build_only else "PASS"
    all_ok = len(records) == len(manifest["jobs_list"]) and all(r["status"] == expected_ok for r in records)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
