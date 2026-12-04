#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_gemmini.py — Gemmini 远端一键编译、RoCC 审计、并发 Verilator 仿真与日志回传主入口。

用法示例（从 Gemmini 目录执行）：
  python3 run/scripts/run_gemmini.py --probe
  python3 run/scripts/run_gemmini.py --list
  python3 run/scripts/run_gemmini.py --all --build-only
  python3 run/scripts/run_gemmini.py --case smoke_matmul l1_simple l1_mlayer ah16_gemm --jobs 8
  python3 run/scripts/run_gemmini.py                       # 一键运行全部已注册用例

个人账号覆盖优先级：
  CLI (--user / --host / --port / --remote-work-dir)
  > 环境变量 (GEMMINI_SSH_USER / GEMMINI_SSH_HOST / GEMMINI_SSH_PORT / GEMMINI_REMOTE_WORK_DIR)
  > run/configs/host.local.json
  > run/configs/host.json (通用共享配置)
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import datetime as dt
import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

SCRIPTS_DIR = Path(__file__).resolve().parent
RUN_DIR = SCRIPTS_DIR.parent
GEMMINI_DIR = RUN_DIR.parent
REF_ROOT = GEMMINI_DIR.parent
CONFIGS_DIR = RUN_DIR / "configs"
HOST_JSON = CONFIGS_DIR / "host.json"
HOST_LOCAL_JSON = CONFIGS_DIR / "host.local.json"
CASES_JSON = CONFIGS_DIR / "cases.json"
BENCHMARKS_JSON = CONFIGS_DIR / "benchmarks.json"
RESULTS_DIR = RUN_DIR / "log"
LOGS_DIR = RESULTS_DIR / "cases"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> dict[str, Any]:
    unknown = {"commit": "unknown", "gemmini_dirty": True}
    if not shutil.which("git"):
        return unknown
    p_root = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=GEMMINI_DIR,
        capture_output=True,
        text=True,
    )
    if p_root.returncode:
        return unknown
    repo_root = Path(p_root.stdout.strip()).resolve()
    if repo_root not in {GEMMINI_DIR, REF_ROOT}:
        return unknown
    script = Path(__file__).resolve().relative_to(repo_root)
    p_tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", script.as_posix()],
        cwd=repo_root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if p_tracked.returncode:
        return unknown
    p_rev = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    p_st = subprocess.run(
        ["git", "status", "--porcelain", "--", GEMMINI_DIR.relative_to(repo_root).as_posix()],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    return {
        "commit": p_rev.stdout.strip() if p_rev.returncode == 0 else "unknown",
        "gemmini_dirty": bool(p_st.stdout.strip()) if p_st.returncode == 0 else True,
    }


def resolve_host_cfg(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_json(HOST_JSON)
    if HOST_LOCAL_JSON.is_file():
        local_override = load_json(HOST_LOCAL_JSON)
        for k, v in local_override.items():
            if k != "description" and v not in (None, ""):
                cfg[k] = v

    env_map = {
        "GEMMINI_SSH_USER": "user",
        "GEMMINI_SSH_HOST": "ip",
        "GEMMINI_SSH_PORT": "port",
        "GEMMINI_REMOTE_WORK_DIR": "remote_work_dir",
    }
    for env_key, cfg_key in env_map.items():
        val = os.environ.get(env_key)
        if val:
            cfg[cfg_key] = int(val) if cfg_key == "port" else val

    if getattr(args, "user", None):
        cfg["user"] = args.user
    if getattr(args, "host", None):
        cfg["ip"] = args.host
    if getattr(args, "port", None):
        cfg["port"] = int(args.port)
    if getattr(args, "remote_work_dir", None):
        cfg["remote_work_dir"] = args.remote_work_dir

    user = str(cfg.get("user", "")).strip()
    if not user or user.startswith("<"):
        raise SystemExit(
            "ERROR: 未配置远端 SSH 用户名。\n"
            "请任选一种方式配置（严禁写入密码或私钥）：\n"
            "  1) 复制 Gemmini/run/configs/host.local.example.json 为同目录的 host.local.json 并填写 user；\n"
            "  2) 设置环境变量 GEMMINI_SSH_USER=<your_user>；\n"
            "  3) 命令行传入 --user <your_user>。"
        )
    # Treat the old sample's literal path as an unset override.
    if cfg.get("remote_work_dir") in (None, "", "/home/<your_s202_username>/gemmini_work"):
        tmpl = cfg.get("remote_work_dir_template", "/home/{user}/gemmini_work")
        cfg["remote_work_dir"] = tmpl.format(user=user)
    return cfg


def ssh_target(host_cfg: dict[str, Any]) -> str:
    return f"{host_cfg['user']}@{host_cfg['ip']}"


def ssh_cmd(host_cfg: dict[str, Any], remote_command: str) -> list[str]:
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-p",
        str(host_cfg.get("port", 22)),
        ssh_target(host_cfg),
        remote_command,
    ]


def scp_cmd(host_cfg: dict[str, Any], src: str, dst: str) -> list[str]:
    return [
        "scp",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-P",
        str(host_cfg.get("port", 22)),
        src,
        dst,
    ]


def build_probe_script(host_cfg: dict[str, Any]) -> str:
    kit = host_cfg["kit_root"]
    rwork = host_cfg["remote_work_dir"]
    cfg_sim = str(host_cfg.get("sim_bin") or "")
    cfg_gcc = str(host_cfg.get("gcc_bin") or "")
    cfg_objdump = str(host_cfg.get("objdump_bin") or "")
    return (
        "set -euo pipefail; "
        "echo HOST=$(hostname); "
        "echo OS=$(uname -sr); "
        "echo NPROC=$(nproc); "
        "df -h /home | tail -n 1; "
        f"if [ ! -r {shlex.quote(kit)}/env.sh ]; then echo 'ERROR: kit env.sh not readable: {kit}/env.sh' >&2; exit 1; fi; "
        "echo KIT_ENV=OK; "
        f"source {shlex.quote(kit)}/env.sh; "
        f"EFFECTIVE_GCC={shlex.quote(cfg_gcc)}; "
        'if [ -z "$EFFECTIVE_GCC" ]; then EFFECTIVE_GCC="${RISCV_GCC:-}"; fi; '
        'if [ -z "$EFFECTIVE_GCC" ] || [ ! -x "$EFFECTIVE_GCC" ]; then echo "ERROR: RISCV_GCC not executable: $EFFECTIVE_GCC" >&2; exit 1; fi; '
        'echo "RISCV_GCC=$EFFECTIVE_GCC"; '
        '"$EFFECTIVE_GCC" --version | head -n 1; '
        f"EFFECTIVE_OBJDUMP={shlex.quote(cfg_objdump)}; "
        'if [ -z "$EFFECTIVE_OBJDUMP" ]; then EFFECTIVE_OBJDUMP="$(dirname "$EFFECTIVE_GCC")/riscv64-unknown-elf-objdump"; fi; '
        'if [ ! -x "$EFFECTIVE_OBJDUMP" ]; then echo "ERROR: objdump not executable: $EFFECTIVE_OBJDUMP" >&2; exit 1; fi; '
        'echo "OBJDUMP=OK:$EFFECTIVE_OBJDUMP"; '
        f"EFFECTIVE_SIM={shlex.quote(cfg_sim)}; "
        'if [ -z "$EFFECTIVE_SIM" ]; then EFFECTIVE_SIM="${GEMMINI_SIM:-}"; fi; '
        'if [ -z "$EFFECTIVE_SIM" ] || [ ! -x "$EFFECTIVE_SIM" ]; then echo "ERROR: Gemmini simulator not executable: $EFFECTIVE_SIM" >&2; exit 1; fi; '
        'echo "GEMMINI_SIM=OK:$EFFECTIVE_SIM"; '
        "python3 --version; "
        f"mkdir -p {shlex.quote(rwork)}; "
        f"if [ ! -w {shlex.quote(rwork)} ]; then echo 'ERROR: remote work dir not writable: {rwork}' >&2; exit 1; fi; "
        f"echo REMOTE_WORK_DIR=WRITABLE:{shlex.quote(rwork)}"
    )


def cmd_probe(host_cfg: dict[str, Any]) -> int:
    print(f"=== Probing {host_cfg['host_alias']} ({ssh_target(host_cfg)}:{host_cfg.get('port', 22)}) ===")
    print(f"Expected Ed25519 fingerprint: {host_cfg.get('ed25519_fingerprint', 'not set')}")
    remote_script = build_probe_script(host_cfg)
    proc = subprocess.run(ssh_cmd(host_cfg, remote_script))
    if proc.returncode != 0:
        print(f"ERROR: probe failed (rc={proc.returncode})", file=sys.stderr)
        return proc.returncode
    print("=== Probe PASSED ===")
    return 0


def cmd_list(cases_cfg: dict[str, Any]) -> int:
    print(f"{'CASE_ID':18s} {'SUITE':12s} {'MODES':14s} {'WORK':12s} {'REF_C'}")
    print("-" * 92)
    for c in cases_cfg["cases"]:
        modes = ",".join(c["modes"])
        work = f"{c['work_count']} {c['work_unit']}"
        reference = c.get("ref_c") or ", ".join(c.get("ref_deps", [])) or "(standalone)"
        print(f"{c['id']:18s} {c['suite']:12s} {modes:14s} {work:12s} {reference}")
    return 0


def select_jobs(
    cases_cfg: dict[str, Any],
    case_ids: list[str] | None,
    suites: list[str] | None,
    mode_arg: str,
    default_timeout_sec: int,
    default_max_cycles: int,
    cli_timeout_sec: int | None = None,
    cli_max_cycles: int | None = None,
) -> list[dict[str, Any]]:
    all_cases = cases_cfg["cases"]
    by_id: dict[str, dict[str, Any]] = {}
    for c in all_cases:
        cid = c["id"]
        if cid in by_id:
            raise SystemExit(f"Duplicate case_id '{cid}' in the selected registry")
        by_id[cid] = c

    selected_cases: list[dict[str, Any]] = []
    if case_ids:
        seen_cids: set[str] = set()
        for cid in case_ids:
            if cid not in by_id:
                raise SystemExit(f"Unknown case_id '{cid}'. Available: {', '.join(sorted(by_id.keys()))}")
            if cid in seen_cids:
                print(f"[WARN] Deduplicated repeated --case '{cid}'", file=sys.stderr)
                continue
            seen_cids.add(cid)
            selected_cases.append(by_id[cid])
    elif suites:
        suite_set = set(suites)
        selected_cases = [c for c in all_cases if c["suite"] in suite_set]
        if not selected_cases:
            raise SystemExit(f"No cases matched suites: {suites}")
    else:
        selected_cases = list(all_cases)

    jobs: list[dict[str, Any]] = []
    seen_job_keys: set[str] = set()
    for c in selected_cases:
        supported = c["modes"]
        if len(supported) != len(set(supported)):
            raise SystemExit(f"Duplicate modes in the selected registry for case '{c['id']}': {supported}")
        if mode_arg in ("auto", "both"):
            modes = list(supported)
        elif mode_arg in supported:
            modes = [mode_arg]
        else:
            continue

        job_timeout = (
            cli_timeout_sec
            if cli_timeout_sec is not None
            else max(default_timeout_sec, int(c.get("timeout_sec", 0)))
        )
        job_max_cycles = (
            cli_max_cycles
            if cli_max_cycles is not None
            else max(default_max_cycles, int(c.get("max_cycles", 0)))
        )

        for m in modes:
            job_key = f"{c['id']}_{m}"
            if job_key in seen_job_keys:
                raise SystemExit(f"Duplicate job_key '{job_key}' generated during job selection")
            seen_job_keys.add(job_key)
            ref_c = c.get("ref_c")
            jobs.append(
                {
                    "case_id": c["id"],
                    "suite": c["suite"],
                    "mode": m,
                    "src": c["src"],
                    **({"fixture": c["fixture"]} if "fixture" in c else {}),
                    "ref_c": ref_c,
                    "ref_c_bundled": ref_c,
                    "ref_deps": c.get("ref_deps", []),
                    "ref_flags": c.get("ref_flags", []),
                    "cflags": c.get("cflags", []),
                    "ldflags": c.get("ldflags", []),
                    "libs": c.get("libs", []),
                    "work_unit": c["work_unit"],
                    "work_count": c["work_count"],
                    "scale_desc": c["scale_desc"],
                    "timeout_sec": job_timeout,
                    "max_cycles": job_max_cycles,
                }
            )
    if not jobs:
        raise SystemExit(f"No runnable (case, mode) jobs matched filter (mode={mode_arg}).")
    return jobs


def _scrub_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    """Strip local host UID/GID/username/groupname metadata from shared source snapshots."""
    ti.uid = 0
    ti.gid = 0
    ti.uname = ""
    ti.gname = ""
    return ti


def create_bundle(
    bundle_path: Path,
    manifest: dict[str, Any],
    jobs: list[dict[str, Any]],
    ref_root: Path = REF_ROOT,
) -> dict[str, str]:
    """Create minimal source tarball (with scrubbed tar owner metadata) and return per-file SHA256 map."""
    file_hashes: dict[str, str] = {}
    with tarfile.open(bundle_path, "w:gz") as tf:
        manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        info = _scrub_tarinfo(tarfile.TarInfo("manifest.json"))
        info.size = len(manifest_bytes)
        tf.addfile(info, io.BytesIO(manifest_bytes))
        file_hashes["manifest.json"] = hashlib.sha256(manifest_bytes).hexdigest()

        runner_path = SCRIPTS_DIR / "remote_runner.py"
        tf.add(runner_path, arcname="remote_runner.py", filter=_scrub_tarinfo)
        file_hashes["remote_runner.py"] = sha256_file(runner_path)

        common_dir = GEMMINI_DIR / "common"
        for p in sorted(common_dir.rglob("*")):
            if p.is_file():
                arc = p.relative_to(GEMMINI_DIR).as_posix()
                tf.add(p, arcname=arc, filter=_scrub_tarinfo)
                file_hashes[arc] = sha256_file(p)

        for j in jobs:
            fixture = j.get("fixture")
            source_paths = [j["src"]]
            if fixture:
                source_paths.append(fixture["generator"])
                header = fixture["header"]
                if header not in file_hashes:
                    generated = subprocess.run(
                        [sys.executable, str(GEMMINI_DIR / fixture["generator"])],
                        stdout=subprocess.PIPE,
                        check=True,
                    ).stdout
                    info = _scrub_tarinfo(tarfile.TarInfo(header))
                    info.size = len(generated)
                    tf.addfile(info, io.BytesIO(generated))
                    file_hashes[header] = hashlib.sha256(generated).hexdigest()
            for arc in source_paths:
                src_abs = GEMMINI_DIR / arc
                if not src_abs.is_file():
                    raise FileNotFoundError(f"Case source missing: {src_abs}")
                if arc not in file_hashes:
                    tf.add(src_abs, arcname=arc, filter=_scrub_tarinfo)
                    file_hashes[arc] = sha256_file(src_abs)

            ref_files = [j["ref_c"]] if j["ref_c"] else []
            for ref_path in [*ref_files, *j.get("ref_deps", [])]:
                ref_abs = ref_root / ref_path
                if not ref_abs.is_file():
                    raise FileNotFoundError(f"Reference file missing: {ref_abs}")
                if ref_path not in file_hashes:
                    tf.add(ref_abs, arcname=ref_path, filter=_scrub_tarinfo)
                    file_hashes[ref_path] = sha256_file(ref_abs)

    return file_hashes


def verify_fetched_run(
    run_id: str,
    jobs: list[dict[str, Any]],
    remote_res: dict[str, Any],
    local_run_dir: Path,
) -> list[str]:
    errors: list[str] = []
    if remote_res.get("run_id") != run_id:
        errors.append(f"run_id mismatch: expected {run_id}, got {remote_res.get('run_id')}")

    expected_list = [f"{j['case_id']}_{j['mode']}" for j in jobs]
    expected_counts = Counter(expected_list)
    dup_expected = sorted(k for k, v in expected_counts.items() if v > 1)
    if dup_expected:
        errors.append(f"duplicate expected job_keys: {dup_expected}")

    records = remote_res.get("records", [])
    actual_list = [r.get("job_key") for r in records]
    actual_counts = Counter(actual_list)
    dup_actual = sorted(str(k) for k, v in actual_counts.items() if v > 1)
    if dup_actual:
        errors.append(f"duplicate fetched job records: {dup_actual}")

    if len(records) != len(jobs):
        errors.append(f"record count mismatch: expected {len(jobs)}, got {len(records)}")

    expected_keys = set(expected_list)
    actual_keys = set(actual_list)

    missing = sorted(expected_keys - actual_keys)
    extra = sorted(str(k) for k in (actual_keys - expected_keys))
    if missing:
        errors.append(f"missing job records: {missing}")
    if extra:
        errors.append(f"unexpected extra job records: {extra}")

    for r in records:
        for field in ("build_log", "rocc_log", "sim_log"):
            rel = r.get(field)
            if rel:
                local_file = local_run_dir / Path(rel).name
                if not local_file.is_file():
                    errors.append(f"missing fetched log file: {local_file.name}")

    return errors


def _normalize_elf_path(val: Any) -> Any:
    if isinstance(val, str) and val:
        return f"build/{Path(val).name}"
    return val


def _canonical_cflags(cflags: list[str] | None) -> tuple[str, ...]:
    if not isinstance(cflags, list):
        return ()
    return tuple(str(tok) for tok in cflags)


def _describe_cflags(cflags: list[str] | tuple[str, ...]) -> str:
    if not cflags:
        return "未记录 effective_cflags（旧版归档）"
    interesting = [
        tok
        for tok in cflags
        if tok.startswith(("-O", "-march=", "-mabi=", "-fno-", "-ffp-contract=", "-ffast-math", "-ffinite-math-only"))
    ]
    shown = interesting if interesting else list(cflags)
    return " ".join(shown)


def _resolve_actual_sim_bin(rdir: Path, rres: dict[str, Any]) -> str:
    """Resolve the actual simulator binary executed for a run (remote_results.sim_bin > manifest.sim_bin > kit_env.GEMMINI_SIM)."""
    direct = str(rres.get("sim_bin") or "").strip()
    if direct:
        return direct
    bundle_path = rdir / "source_bundle.tar.gz"
    if bundle_path.is_file():
        try:
            with tarfile.open(bundle_path, "r:gz") as tf:
                member = tf.getmember("manifest.json")
                f = tf.extractfile(member)
                if f is not None:
                    mdata = json.loads(f.read().decode("utf-8"))
                    msim = str(mdata.get("sim_bin") or "").strip()
                    if msim:
                        return msim
        except (KeyError, tarfile.TarError, json.JSONDecodeError, OSError):
            pass
    return str(rres.get("kit_env", {}).get("GEMMINI_SIM") or "").strip()


def _reference_fingerprint_path(arc: str) -> str:
    parts = Path(arc).parts
    if len(parts) == 5 and parts[:2] == ("app_ref", "app") and parts[2] in {
        "l1", "aihot_fp32", "case_world",
    }:
        return f"ref_c/{parts[2]}/{parts[-1]}"
    if arc == "app_ref/sw/design/cpu/perf_monitor.h":
        return "ref_c/l1/perf_monitor.h"
    return arc


def _extract_case_fingerprints(rdir: Path, meta: dict[str, Any]) -> dict[str, tuple[Any, ...]]:
    """Build per-job_key source+flag fingerprints from archived manifest.json and bundled_files_sha256."""
    hashes = meta.get("bundled_files_sha256")
    bundle_path = rdir / "source_bundle.tar.gz"
    if not isinstance(hashes, dict) or not bundle_path.is_file():
        return {}
    try:
        with tarfile.open(bundle_path, "r:gz") as tf:
            member = tf.getmember("manifest.json")
            f = tf.extractfile(member)
            if f is None:
                return {}
            manifest = json.loads(f.read().decode("utf-8"))
    except (KeyError, tarfile.TarError, json.JSONDecodeError, OSError):
        return {}

    common_hashes = tuple(
        sorted(
            (k[4:] if k.startswith("src/common/") else k, v)
            for k, v in hashes.items()
            if k.startswith(("common/", "src/common/"))
        )
    )
    fps: dict[str, tuple[Any, ...]] = {}
    for job in manifest.get("jobs_list", []):
        job_key = f"{job['case_id']}_{job['mode']}"
        src_rel = job.get("src", "")
        src_hash = hashes.get(src_rel, "")
        ref_arcs: list[str] = []
        if job.get("ref_c_bundled"):
            ref_arcs.append(job["ref_c_bundled"])
        for dep in job.get("ref_deps", []):
            ref_arcs.append(dep if dep.startswith("ref_c/") else f"app_ref/{dep}")
        ref_hashes = tuple(sorted(
            (_reference_fingerprint_path(arc), hashes.get(arc, "")) for arc in set(ref_arcs)
        ))
        norm_cflags = tuple(f for f in job.get("cflags", []) if f != "-DGEMMINI_USE_ROCC")
        fps[job_key] = (
            Path(src_rel).name,  # Driver files may move between suite directories.
            src_hash,
            common_hashes,
            ref_hashes,
            tuple(job.get("ref_flags", [])),
            norm_cflags,
            tuple(job.get("ldflags", [])),
            tuple(job.get("libs", [])),
        )
    return fps


def _passed_e2e_cycles(row: dict[str, Any]) -> int | None:
    cycles = row.get("e2e_cycles")
    if row.get("status") == "PASS" and isinstance(cycles, int) and cycles > 0:
        return cycles
    return None


def _sanitize_cli_args(argv: list[str]) -> list[str]:
    """Redact user-specific options before archiving metadata."""
    redacted_flags = {"--user", "--remote-work-dir", "--ref-root"}
    out: list[str] = []
    skip_next = False
    for tok in argv:
        if skip_next:
            out.append("<redacted>")
            skip_next = False
            continue
        if tok in redacted_flags:
            out.append(tok)
            skip_next = True
            continue
        matched_prefix = next((f"{flag}=" for flag in redacted_flags if tok.startswith(f"{flag}=")), None)
        if matched_prefix:
            out.append(f"{matched_prefix}<redacted>")
        else:
            out.append(tok)
    return out


def _compatible_speedup(scalar: dict[str, Any], rocc: dict[str, Any]) -> float | None:
    scalar_e2e = _passed_e2e_cycles(scalar)
    rocc_e2e = _passed_e2e_cycles(rocc)
    fields = ("_effective_cflags", "_sim_bin", "_case_fingerprint", "scale_desc", "work_unit", "work_count")
    if (scalar_e2e and rocc_e2e and scalar.get("work_unit") != "selftest"
            and all(scalar.get(key) and scalar[key] == rocc.get(key) for key in fields)):
        return scalar_e2e / rocc_e2e
    return None


def _table_text(value: str) -> str:
    return " ".join(value.splitlines()).replace("|", r"\|")


def _result_cell(row: dict[str, Any], registered: bool, report_dir: Path) -> str:
    if not row:
        return "未运行" if registered else "—"
    cycles = _passed_e2e_cycles(row)
    if cycles:
        value = f"{cycles:,}"
        if row.get("work_unit") != "selftest" and row.get("work_count"):
            value += f"（{cycles / row['work_count']:.4f}）"
    else:
        value = row["status"]
    log = row.get("local_sim_log") or row.get("local_rocc_log") or row.get("local_build_log")
    if log:
        target = quote(Path(os.path.relpath(GEMMINI_DIR / log, report_dir)).as_posix())
        return f"[{value}]({target})"
    return value


def _append_case_results(
    lines: list[str],
    by_case: dict[str, dict[str, dict[str, Any]]],
    cases_by_id: dict[str, dict[str, Any]],
    report_dir: Path,
    build_only: bool = False,
) -> None:
    tables: dict[str, list[str]] = {}
    speedups: list[float] = []
    for case_id, modes in by_case.items():
        case = cases_by_id[case_id]
        ref_id = case.get("ref_case_id")
        case_label = f"`{case_id}`"
        if ref_id and ref_id != case_id:
            case_label += f"<br>ref_hw `{ref_id}`"
        scalar = modes.get("scalar", {})
        rocc = modes.get("rocc", {})
        scalar_cell = _result_cell(scalar, "scalar" in case["modes"], report_dir)
        rocc_cell = _result_cell(rocc, "rocc" in case["modes"], report_dir)
        table = tables.setdefault(case["suite"], [])
        if build_only:
            table.append(f"| {case_label} | {scalar_cell} | {rocc_cell} |")
            continue

        speedup = _compatible_speedup(scalar, rocc)
        factor = "—"
        if speedup is not None:
            speedups.append(speedup)
            factor = f"{speedup:.2f}×"
        elif _passed_e2e_cycles(scalar) and _passed_e2e_cycles(rocc):
            factor = "口径不同"

        measurements = []
        for mode, row in modes.items():
            if _passed_e2e_cycles(row):
                work = "原 C 自测" if row["work_unit"] == "selftest" else f"{row['work_count']:,} {row['work_unit']}"
                measurements.append((mode, row["scale_desc"], work))
        scale, work = case["scale_desc"], "—"
        if measurements:
            _, scale, work = measurements[0]
        if len(measurements) == 2 and measurements[0][1:] != measurements[1][1:]:
            scale = "<br>".join(f"{mode}: {desc}" for mode, desc, _ in measurements)
            work = "<br>".join(f"{mode}: {amount}" for mode, _, amount in measurements)
        table.append(
            f"| {case_label} | {_table_text(scale)} | {_table_text(work)} | {scalar_cell} | {rocc_cell} | {factor} |"
        )

    if build_only:
        lines.extend(["", "## 逐用例编译与指令检查", "", "点击状态查看原始日志。`—` 表示该用例未配置此路径。"])
        header = "| 用例 | Rocket 标量 | Gemmini RoCC |"
        divider = "|---|---|---|"
    else:
        lines.extend([
            "",
            "## Gemmini 端到端加速对比",
            "",
            f"可比较 {len(speedups)} 个用例。RoCC 更快 {sum(v > 1 for v in speedups)} 个、"
            f"更慢 {sum(v < 1 for v in speedups)} 个、持平 {sum(v == 1 for v in speedups)} 个。",
            "",
            "## 逐用例端到端结果",
            "",
            "数值表示通过校验的结果，格式为 **E2E 拍数（拍/工作项）**。点击拍数或状态查看原始日志。"
            "`—` 在路径列表示该用例未配置此路径。已配置但本次无记录的路径标为 `未运行`。",
            "",
            "本机加速比按同口径的 Rocket E2E ÷ Gemmini RoCC E2E 计算。",
        ])
        header = "| 用例 | 实测规格 | 工作量 | Rocket 标量 | Gemmini RoCC | 本机加速比 |"
        divider = "|---|---|---|---:|---:|---:|"
    for suite, rows in tables.items():
        lines.extend(["", f"### {suite}", "", header, divider, *rows])


def render_summary(
    run_id: str,
    host_cfg: dict[str, Any],
    cases_cfg: dict[str, Any],
    remote_res: dict[str, Any],
    local_run_dir: Path,
    run_meta: dict[str, Any],
    publish_top_level: bool,
) -> tuple[str, list[dict[str, Any]]]:
    records = remote_res["records"]
    cases_by_id = {c["id"]: c for c in cases_cfg["cases"]}
    effective_cflags = list(remote_res.get("effective_cflags", []))
    cflags_tuple = _canonical_cflags(effective_cflags)
    if publish_top_level:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    enriched: list[dict[str, Any]] = []
    for r in records:
        cycles = r.get("cycles")
        e2e_cycles = r.get("e2e_cycles")
        work_count = r.get("work_count")
        case = cases_by_id.get(r["case_id"], {})
        aligned = case.get("kernel_boundary_aligned", True)
        kernel_cpw_valid = (r.get("mode") != "rocc") or aligned
        cpw = round(cycles / work_count, 4) if (cycles is not None and work_count and kernel_cpw_valid) else None
        e2e_cpw = round(e2e_cycles / work_count, 4) if (e2e_cycles is not None and work_count) else None
        cycles_outside_kernel = (e2e_cycles - cycles) if (e2e_cycles is not None and cycles is not None) else None

        sim_log_local = (
            (local_run_dir / Path(r["sim_log"]).name).relative_to(GEMMINI_DIR).as_posix()
            if r.get("sim_log")
            else ""
        )
        build_log_local = (
            (local_run_dir / Path(r["build_log"]).name).relative_to(GEMMINI_DIR).as_posix()
            if r.get("build_log")
            else ""
        )
        rocc_log_local = (
            (local_run_dir / Path(r["rocc_log"]).name).relative_to(GEMMINI_DIR).as_posix()
            if r.get("rocc_log")
            else ""
        )
        row = dict(r)
        row["ref_case_id"] = case.get("ref_case_id")
        row["elf_path"] = _normalize_elf_path(row.get("elf_path"))
        row["cycles_per_work"] = cpw
        row["e2e_cycles_per_work"] = e2e_cpw
        row["cycles_outside_kernel"] = cycles_outside_kernel
        row["local_sim_log"] = sim_log_local
        row["local_build_log"] = build_log_local
        row["local_rocc_log"] = rocc_log_local
        enriched.append(row)

    full_json = {
        "schema_version": 2,
        "run_id": run_id,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": run_meta["git_commit"],
        "gemmini_dirty": run_meta["gemmini_dirty"],
        "source_bundle_sha256": run_meta["source_bundle_sha256"],
        "source_bundle_local": (local_run_dir / "source_bundle.tar.gz").relative_to(GEMMINI_DIR).as_posix(),
        "host": {
            "alias": host_cfg["host_alias"],
            "ip": host_cfg["ip"],
            "hostname": remote_res.get("hostname", ""),
            "kit_root": host_cfg["kit_root"],
            "gemmini_hw": host_cfg.get("gemmini_hw", {}),
        },
        "build_only": remote_res["build_only"],
        "jobs": remote_res["jobs"],
        "max_cycles": remote_res["max_cycles"],
        "effective_cflags": effective_cflags,
        "records": enriched,
    }
    full_json_text = json.dumps(full_json, indent=2, ensure_ascii=False) + "\n"
    (local_run_dir / "results.json").write_text(full_json_text, encoding="utf-8")
    if publish_top_level:
        (RESULTS_DIR / "results.json").write_text(full_json_text, encoding="utf-8")

    csv_fields = [
        "case_id",
        "ref_case_id",
        "suite",
        "mode",
        "status",
        "build_ok",
        "rocc_gate_ok",
        "rocc_total",
        "rocc_non_flush",
        "fp32_fma_insns",
        "sim_rc",
        "cycles",
        "e2e_cycles",
        "cycles_outside_kernel",
        "instret",
        "e2e_instret",
        "work_count",
        "work_unit",
        "cycles_per_work",
        "e2e_cycles_per_work",
        "mismatch",
        "nan_or_inf",
        "max_abs_err_e6",
        "sim_wall_s",
        "local_sim_log",
        "fail_reasons",
        "note",
    ]
    csv_targets = [local_run_dir / "results.csv"]
    if publish_top_level:
        csv_targets.append(RESULTS_DIR / "results.csv")
    for csv_path in csv_targets:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
            writer.writeheader()
            for row in enriched:
                out_row = dict(row)
                out_row["fail_reasons"] = "; ".join(row.get("fail_reasons", []))
                writer.writerow(out_row)

    actual_sim_bin = _resolve_actual_sim_bin(local_run_dir, remote_res)
    case_fps = _extract_case_fingerprints(local_run_dir, run_meta)
    by_case: dict[str, dict[str, dict[str, Any]]] = {}
    for row in enriched:
        r_copy = dict(row)
        r_copy["_effective_cflags"] = cflags_tuple
        r_copy["_sim_bin"] = actual_sim_bin
        r_copy["_case_fingerprint"] = case_fps.get(row["job_key"])
        by_case.setdefault(row["case_id"], {})[row["mode"]] = r_copy

    dirty_note = "（工作区有未提交改动，完整源码已快照归档）" if run_meta["gemmini_dirty"] else ""
    cflags_desc = _describe_cflags(effective_cflags)
    ok_status = "BUILT" if remote_res["build_only"] else "PASS"
    ok_count = sum(row["status"] == ok_status for row in enriched)
    lines: list[str] = [
        "# Gemmini 测试结果",
        "",
        f"- **结果** {len(by_case)} 个用例，{ok_count}/{len(enriched)} 项任务 {ok_status}。",
        f"- **平台** `{host_cfg['host_alias']}` · Gemmini Verilator · `GemminiRocketConfig`。",
        f"- **批次** `{run_id}` · {full_json['generated_at']}。",
    ]

    failed_rows = [r for r in enriched if r.get("fail_reasons")]
    footer = [
        "", "## 运行记录", "",
        f"- 源码为 Git `{run_meta['git_commit']}`{dirty_note}。",
        f"- 编译参数 `{cflags_desc}`。",
        "- 逐任务字段见 [CSV](results.csv)，运行环境和源码快照见 [JSON](results.json)。",
    ]
    if failed_rows:
        footer.extend(["", "## 失败与门禁拦截明细", ""])
        for r in failed_rows:
            footer.append(f"- `{r['job_key']}` (`{r['status']}`) · {'; '.join(r['fail_reasons'])}")

    targets = [local_run_dir]
    if publish_top_level:
        targets.append(RESULTS_DIR)
    for report_dir in targets:
        report = lines.copy()
        _append_case_results(report, by_case, cases_by_id, report_dir, build_only=remote_res["build_only"])
        (report_dir / "summary.md").write_text("\n".join(report + footer) + "\n", encoding="utf-8")
    return (local_run_dir / "summary.md").read_text(encoding="utf-8"), enriched


def print_console_table(records: list[dict[str, Any]]) -> None:
    print()
    print(
        f"{'CASE_ID':15s} {'MODE':7s} {'STATUS':10s} {'ROCC(tot/nf)':12s} "
        f"{'KERNEL':9s} {'E2E':9s} {'K/WORK':9s} {'E2E/W':9s} {'WALL(s)':7s}"
    )
    print("-" * 96)
    for r in records:
        rocc_s = f"{r['rocc_total']}/{r['rocc_non_flush']}"
        cyc_s = str(r["cycles"]) if r.get("cycles") is not None else "-"
        e2e_s = str(r["e2e_cycles"]) if r.get("e2e_cycles") is not None else "-"
        cpw_s = f"{r['cycles_per_work']:.4f}" if r.get("cycles_per_work") is not None else "-"
        ecpw_s = f"{r['e2e_cycles_per_work']:.4f}" if r.get("e2e_cycles_per_work") is not None else "-"
        wall_s = f"{r['sim_wall_s']:.1f}" if r.get("sim_ran") else "-"
        print(
            f"{r['case_id']:15s} {r['mode']:7s} {r['status']:10s} {rocc_s:12s} "
            f"{cyc_s:9s} {e2e_s:9s} {cpw_s:9s} {ecpw_s:9s} {wall_s:7s}"
        )


def cmd_merge(
    base_host_cfg: dict[str, Any],
    cases_cfg: dict[str, Any],
    run_ids: list[str],
    prefer_latest: bool = False,
) -> int:
    """Merge verified full-sim run archives into the shared report directory."""
    if len(run_ids) != len(set(run_ids)):
        dups = sorted(k for k, v in Counter(run_ids).items() if v > 1)
        print(f"ERROR: duplicate run_id(s) passed to --merge: {dups}", file=sys.stderr)
        return 1

    cases_by_id = {c["id"]: c for c in cases_cfg["cases"]}
    merged_by_key: dict[str, dict[str, Any]] = {}
    merged_fp_by_key: dict[str, tuple[Any, ...] | None] = {}
    conflicts: list[dict[str, Any]] = []
    obsolete_jobs: list[dict[str, str]] = []
    ref_flag_shifts: dict[str, dict[str, Any]] = {}
    source_meta: list[dict[str, Any]] = []

    expected_cflags: tuple[str, ...] | None = None
    expected_sim_bin: str | None = None
    first_rid: str | None = None

    for rid in run_ids:
        rdir = LOGS_DIR / rid
        meta_path = rdir / "run_meta.json"
        res_path = rdir / "remote_results.json"
        if not meta_path.is_file() or not res_path.is_file():
            print(f"ERROR: run archive incomplete or missing: {rdir}", file=sys.stderr)
            return 1
        meta = load_json(meta_path)
        rres = load_json(res_path)
        if meta.get("fetch_verify_errors"):
            print(f"ERROR: refusing to merge run with fetch_verify_errors: {rid}", file=sys.stderr)
            return 1
        if rres.get("build_only"):
            print(f"ERROR: refusing to merge build-only run: {rid}", file=sys.stderr)
            return 1
        records = rres.get("records", [])
        if meta.get("remote_rc") != 0 or not records:
            print(f"ERROR: refusing to merge failed or empty simulation run: {rid}", file=sys.stderr)
            return 1
        non_pass = [r.get("job_key") for r in records if r.get("status") != "PASS"]
        if non_pass:
            print(f"ERROR: refusing to merge run with non-PASS job(s) ({rid}): {non_pass}", file=sys.stderr)
            return 1

        run_cflags = _canonical_cflags(rres.get("effective_cflags"))
        if not run_cflags:
            print(
                f"ERROR: refusing to merge legacy run without effective_cflags: {rid}",
                file=sys.stderr,
            )
            return 1
        run_sim_bin = _resolve_actual_sim_bin(rdir, rres)
        if not run_sim_bin:
            print(f"ERROR: refusing to merge run with unknown simulator binary: {rid}", file=sys.stderr)
            return 1

        if expected_cflags is None:
            expected_cflags = run_cflags
            expected_sim_bin = run_sim_bin
            first_rid = rid
        else:
            if run_cflags != expected_cflags:
                print(
                    "ERROR: refusing to merge runs with mismatched effective_cflags:\n"
                    f"  - {first_rid}: {list(expected_cflags)}\n"
                    f"  - {rid}: {list(run_cflags)}",
                    file=sys.stderr,
                )
                return 1
            if run_sim_bin != expected_sim_bin:
                print(
                    "ERROR: refusing to merge runs with mismatched simulator binary:\n"
                    f"  - {first_rid}: {expected_sim_bin}\n"
                    f"  - {rid}: {run_sim_bin}",
                    file=sys.stderr,
                )
                return 1

        source_meta.append(
            {
                "run_id": rid,
                "source_bundle_sha256": meta.get("source_bundle_sha256", ""),
                "git_commit": meta.get("git_commit", ""),
                "jobs": rres.get("jobs"),
                "max_cycles": rres.get("max_cycles"),
                "sim_bin": run_sim_bin,
                "effective_cflags": list(run_cflags),
            }
        )
        run_fps = _extract_case_fingerprints(rdir, meta)
        for rec in records:
            key = rec["job_key"]
            case = cases_by_id.get(rec["case_id"])
            if (case is None or rec["mode"] not in case["modes"] or
                    rec.get("work_count") != case["work_count"] or
                    rec.get("work_unit") != case["work_unit"]):
                obsolete_jobs.append({"run_id": rid, "job_key": key})
                print(f"[MERGE HISTORICAL] {rid}/{key}: outside current case registry or changed mode/work; kept in archive", file=sys.stderr)
                continue
            row = dict(rec)
            row["ref_case_id"] = case.get("ref_case_id")
            row["elf_path"] = _normalize_elf_path(row.get("elf_path"))
            row["source_run_id"] = rid
            cycles = row.get("cycles")
            e2e_cycles = row.get("e2e_cycles")
            wc = row.get("work_count")
            aligned = case.get("kernel_boundary_aligned", True)
            kernel_cpw_valid = (row.get("mode") != "rocc") or aligned
            row["cycles_per_work"] = round(cycles / wc, 4) if (cycles is not None and wc and kernel_cpw_valid) else None
            row["e2e_cycles_per_work"] = round(e2e_cycles / wc, 4) if (e2e_cycles is not None and wc) else None
            row["cycles_outside_kernel"] = (e2e_cycles - cycles) if (e2e_cycles is not None and cycles is not None) else None
            for src_field, dst_field in (("sim_log", "local_sim_log"), ("build_log", "local_build_log"), ("rocc_log", "local_rocc_log")):
                rel = row.get(src_field)
                if rel:
                    local_f = rdir / Path(rel).name
                    if not local_f.is_file():
                        print(f"ERROR: missing log file during merge: {local_f}", file=sys.stderr)
                        return 1
                    row[dst_field] = local_f.relative_to(GEMMINI_DIR).as_posix()
                else:
                    row[dst_field] = ""
            if key in merged_by_key:
                prev = merged_by_key[key]
                prev_fp = merged_fp_by_key.get(key)
                new_fp = run_fps.get(key)
                conflicts.append(
                    {
                        "job_key": key,
                        "prev_run_id": prev["source_run_id"],
                        "prev_status": prev.get("status"),
                        "prev_cycles": prev.get("cycles"),
                        "prev_e2e_cycles": prev.get("e2e_cycles"),
                        "new_run_id": rid,
                        "new_status": row.get("status"),
                        "new_cycles": row.get("cycles"),
                        "new_e2e_cycles": row.get("e2e_cycles"),
                    }
                )
                if (
                    row.get("mode") == "scalar"
                    and prev.get("work_unit") != "selftest"
                    and prev_fp
                    and new_fp
                    and prev_fp[4] != new_fp[4]
                ):
                    ref_flag_shifts[row["case_id"]] = {
                        "prev_run_id": prev["source_run_id"],
                        "new_run_id": rid,
                        "prev_e2e_cycles": prev.get("e2e_cycles"),
                        "prev_ref_flags": prev_fp[4],
                        "new_ref_flags": new_fp[4],
                    }
            merged_by_key[key] = row
            merged_fp_by_key[key] = run_fps.get(key)

    if conflicts and not prefer_latest:
        print(
            "ERROR: conflicting overlapping job_key(s) detected across merged runs "
            "(refusing silent overwrite; pass --prefer-latest to explicitly accept later CLI runs):",
            file=sys.stderr,
        )
        for cf in conflicts:
            print(
                f"  - {cf['job_key']}: {cf['prev_run_id']} ({cf['prev_status']}, kernel={cf['prev_cycles']}, e2e={cf['prev_e2e_cycles']}) "
                f"vs {cf['new_run_id']} ({cf['new_status']}, kernel={cf['new_cycles']}, e2e={cf['new_e2e_cycles']})",
                file=sys.stderr,
            )
        return 1

    if conflicts and prefer_latest:
        for cf in conflicts:
            print(
                f"[MERGE OVERRIDE] {cf['job_key']}: {cf['prev_run_id']} (kernel={cf['prev_cycles']}, e2e={cf['prev_e2e_cycles']}) "
                f"-> {cf['new_run_id']} (kernel={cf['new_cycles']}, e2e={cf['new_e2e_cycles']})",
                file=sys.stderr,
            )

    # Canonical order from cases.json
    ordered: list[dict[str, Any]] = []
    missing_registered: list[str] = []
    for c in cases_cfg["cases"]:
        for m in c["modes"]:
            k = f"{c['id']}_{m}"
            if k in merged_by_key:
                ordered.append(merged_by_key[k])
            else:
                missing_registered.append(k)

    if not ordered:
        print("ERROR: no compatible simulation records to merge", file=sys.stderr)
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ginfo = git_info()
    verified_cflags = list(expected_cflags or ())
    merged_json = {
        "schema_version": 2,
        "merged": True,
        "prefer_latest": prefer_latest,
        "overridden_conflicts": conflicts,
        "obsolete_jobs": obsolete_jobs,
        "effective_cflags": verified_cflags,
        "source_runs": source_meta,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": ginfo["commit"],
        "gemmini_dirty": ginfo["gemmini_dirty"],
        "host": {
            "alias": base_host_cfg["host_alias"],
            "ip": base_host_cfg["ip"],
            "kit_root": base_host_cfg["kit_root"],
            "gemmini_hw": base_host_cfg.get("gemmini_hw", {}),
        },
        "missing_registered_jobs": missing_registered,
        "records": ordered,
    }
    (RESULTS_DIR / "results.json").write_text(
        json.dumps(merged_json, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    csv_fields = [
        "case_id",
        "ref_case_id",
        "suite",
        "mode",
        "status",
        "source_run_id",
        "build_ok",
        "rocc_gate_ok",
        "rocc_total",
        "rocc_non_flush",
        "fp32_fma_insns",
        "sim_rc",
        "cycles",
        "e2e_cycles",
        "cycles_outside_kernel",
        "instret",
        "e2e_instret",
        "work_count",
        "work_unit",
        "cycles_per_work",
        "e2e_cycles_per_work",
        "mismatch",
        "nan_or_inf",
        "max_abs_err_e6",
        "sim_wall_s",
        "local_sim_log",
        "fail_reasons",
        "note",
    ]
    with (RESULTS_DIR / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for row in ordered:
            out_row = dict(row)
            out_row["fail_reasons"] = "; ".join(row.get("fail_reasons", []))
            writer.writerow(out_row)

    by_case: dict[str, dict[str, dict[str, Any]]] = {}
    for row in ordered:
        r_copy = dict(row)
        r_copy["_effective_cflags"] = expected_cflags
        r_copy["_sim_bin"] = expected_sim_bin
        r_copy["_case_fingerprint"] = merged_fp_by_key.get(row["job_key"])
        by_case.setdefault(row["case_id"], {})[row["mode"]] = r_copy

    pass_cnt = sum(1 for r in ordered if r.get("status") == "PASS")
    cflags_desc = _describe_cflags(verified_cflags)
    lines: list[str] = [
        "# Gemmini 测试结果",
        "",
        f"- **结果** {len(by_case)} 个用例，{pass_cnt}/{len(ordered)} 项任务 PASS。",
        f"- **平台** `{base_host_cfg['host_alias']}` · Gemmini Verilator · `GemminiRocketConfig`。",
        f"- **归档来源** {len(source_meta)} 个实测批次。汇总生成于 {merged_json['generated_at']}。",
    ]
    if missing_registered:
        lines.append(f"- **本报告缺少** {len(missing_registered)} 项已注册任务，任务 ID 见 [JSON](results.json)。")
    _append_case_results(lines, by_case, cases_by_id, RESULTS_DIR)

    baseline_notes: list[str] = []
    for cid, shift in ref_flag_shifts.items():
        modes = by_case.get(cid, {})
        scalar = modes.get("scalar", {})
        rocc = modes.get("rocc", {})
        prev_e2e = shift.get("prev_e2e_cycles")
        if (scalar.get("source_run_id") != shift["new_run_id"] or _compatible_speedup(scalar, rocc) is None
                or not isinstance(prev_e2e, int) or prev_e2e <= 0):
            continue
        prev_flags = " ".join(shift["prev_ref_flags"]) or "无"
        new_flags = " ".join(shift["new_ref_flags"]) or "无"
        baseline_notes.append(
            f"- `{cid}` 的表内倍率使用参数 `{new_flags}` 下的标量基线。"
            f"同规模历史标量使用 `{prev_flags}`，为 {prev_e2e:,} 拍（批次 `{shift['prev_run_id']}`）。"
        )
    if baseline_notes:
        lines.extend(["", "## 标量基线说明", "", *baseline_notes])
    lines.extend([
        "", "## 运行记录", "",
        f"- 各批次编译参数 `{cflags_desc}`。",
        "- 逐任务字段见 [CSV](results.csv)，批次索引、合并记录和历史口径任务见 [JSON](results.json)。",
    ])

    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print_console_table(ordered)
    print(f"\nMerged {len(ordered)} job(s) ({pass_cnt} PASS) from {len(run_ids)} run(s) -> {RESULTS_DIR / 'summary.md'}")
    if missing_registered:
        print(f"Pending registered jobs: {', '.join(missing_registered)}")
    return 0


def build_parser(defaults: dict[str, Any]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gemmini 远端一键编译、RoCC 审计与 Verilator 运行编排工具")
    parser.add_argument("--probe", action="store_true", help="探测远端连通性、工具链与 Gemmini 仿真器状态")
    parser.add_argument("--list", action="store_true", help="列出已注册算子用例")
    parser.add_argument("--merge", nargs="+", metavar="RUN_ID", help="合并一个或多个已校验且编译口径一致的本地实测 run_id 到 run/log/")
    parser.add_argument("--prefer-latest", action="store_true", help="配合 --merge 使用：允许靠后的 run_id 显式覆盖重叠任务并记录冲突明细")
    parser.add_argument("--case", nargs="+", help="指定一个或多个 case_id（局部运行默认仅保存当次归档）")
    parser.add_argument("--suite", nargs="+", help="按套件筛选（如 case_world、aihot_fp32 或 l1），局部运行默认仅保存当次归档")
    parser.add_argument("--all", action="store_true", help="运行全部已注册用例（默认行为，成功后更新 run/log/ 的总报告）")
    parser.add_argument("--benchmarks", action="store_true", help="选择性能补测注册表，结果按批次归档")
    parser.add_argument("--mode", choices=["auto", "scalar", "rocc", "both"], default="auto", help="执行轨道筛选")
    parser.add_argument("--build-only", action="store_true", help="仅远端交叉编译与 RoCC 审计，不运行 Verilator 仿真")
    pub_grp = parser.add_mutually_exclusive_group()
    pub_grp.add_argument("--publish", action="store_true", help="将本次仿真结果发布为 run/log/ 的总报告（即使为局部选例）")
    pub_grp.add_argument("--no-publish", action="store_true", help="仅保存本次汇总到 run/log/cases/<run_id>/")
    parser.add_argument("--jobs", type=int, default=int(defaults.get("jobs", 8)), help="远端并发仿真核数")
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help=f"覆盖全部任务的 Verilator +max-cycles 上限（默认取主机默认值 {defaults.get('max_cycles', 100000000)} 与用例配置较大者）",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help=f"覆盖全部任务的单用例仿真超时秒数（默认取主机默认值 {defaults.get('timeout_sec', 1200)}s 与用例配置较大者）",
    )
    parser.add_argument("--tag", default="", help="附加到 run_id 末尾的自定义标签")
    parser.add_argument("--user", default="", help="覆盖远端 SSH 用户名（优先级高于 host.local.json 和环境变量）")
    parser.add_argument("--host", default="", help="覆盖远端主机 IP/域名")
    parser.add_argument("--port", type=int, default=0, help="覆盖远端 SSH 端口")
    parser.add_argument("--remote-work-dir", default="", help="覆盖远端个人临时工作目录")
    parser.add_argument("--ref-root", type=Path, default=REF_ROOT, metavar="PATH",
                        help="包含共享 ref_c/ 的 ref_hw 根目录（默认取 Gemmini 的上级目录）")
    return parser


def main() -> int:
    base_host_cfg = load_json(HOST_JSON)
    defaults = base_host_cfg.get("defaults", {})
    default_timeout_sec = int(defaults.get("timeout_sec", 1200))
    default_max_cycles = int(defaults.get("max_cycles", 100000000))
    parser = build_parser(defaults)
    args = parser.parse_args()

    if args.benchmarks and (args.publish or args.merge):
        parser.error("--benchmarks 的结果保存到独立批次，不能使用 --publish 或 --merge")
    cases_cfg = load_json(BENCHMARKS_JSON if args.benchmarks else CASES_JSON)
    if args.list:
        return cmd_list(cases_cfg)
    if args.merge:
        return cmd_merge(base_host_cfg, cases_cfg, args.merge, prefer_latest=args.prefer_latest)

    host_cfg = resolve_host_cfg(args)

    if args.probe:
        return cmd_probe(host_cfg)

    jobs = select_jobs(
        cases_cfg,
        args.case,
        args.suite,
        args.mode,
        default_timeout_sec=default_timeout_sec,
        default_max_cycles=default_max_cycles,
        cli_timeout_sec=args.timeout,
        cli_max_cycles=args.max_cycles,
    )
    is_full_run = (not args.case) and (not args.suite) and (args.mode in ("auto", "both"))
    if args.benchmarks or args.build_only or args.no_publish:
        publish_top_level = False
    elif args.publish:
        publish_top_level = True
    else:
        publish_top_level = is_full_run

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]
    suffix_parts = [uid]
    if args.build_only:
        suffix_parts.append("buildonly")
    if args.tag:
        suffix_parts.append(args.tag)
    run_id = f"{ts}_{'_'.join(suffix_parts)}"

    remote_run_dir = f"{host_cfg['remote_work_dir']}/runs/{run_id}"
    local_run_dir = LOGS_DIR / run_id
    if local_run_dir.exists():
        raise SystemExit(f"ERROR: run_id collision: {local_run_dir}")

    manifest_timeout = args.timeout if args.timeout is not None else default_timeout_sec
    manifest_max_cycles = args.max_cycles if args.max_cycles is not None else default_max_cycles
    manifest = {
        "schema_version": 2,
        "run_id": run_id,
        "kit_root": host_cfg["kit_root"],
        "gcc_bin": host_cfg.get("gcc_bin"),
        "sim_bin": host_cfg.get("sim_bin"),
        "objdump_bin": host_cfg.get("objdump_bin"),
        "build_only": args.build_only,
        "jobs": args.jobs,
        "max_cycles": manifest_max_cycles,
        "timeout_sec": manifest_timeout,
        "jobs_list": jobs,
    }
    if args.benchmarks:
        manifest["benchmark"] = True

    print(
        f"=== Gemmini Remote Run: {run_id} ({len(jobs)} job(s), jobs={args.jobs}, "
        f"build_only={args.build_only}, publish_results={publish_top_level}) ==="
    )

    with tempfile.TemporaryDirectory(prefix="gemmini_bundle_") as tmp:
        tmp_path = Path(tmp)
        bundle_tgz = tmp_path / "bundle.tar.gz"
        try:
            bundled_hashes = create_bundle(bundle_tgz, manifest, jobs, ref_root=args.ref_root.resolve())
        except FileNotFoundError as error:
            parser.exit(1, f"ERROR: {error}\n")
        bundle_sha256 = sha256_file(bundle_tgz)

        # 1. Create remote run directory
        p_mkdir = subprocess.run(ssh_cmd(host_cfg, f"mkdir -p {shlex.quote(remote_run_dir)}"))
        if p_mkdir.returncode != 0:
            print(f"ERROR: failed to create remote dir {remote_run_dir}", file=sys.stderr)
            return p_mkdir.returncode

        # 2. Upload minimal bundle
        print(f"[PUSH] Uploading {bundle_tgz.stat().st_size}B bundle -> {host_cfg['host_alias']}:{remote_run_dir}")
        p_scp = subprocess.run(
            scp_cmd(host_cfg, str(bundle_tgz), f"{ssh_target(host_cfg)}:{remote_run_dir}/bundle.tar.gz")
        )
        if p_scp.returncode != 0:
            print("ERROR: failed to upload bundle", file=sys.stderr)
            return p_scp.returncode

        # 3. Execute remote_runner.py on remote host (streaming stdout)
        remote_exec = (
            f"cd {shlex.quote(remote_run_dir)} && "
            f"tar -xmzf bundle.tar.gz && "
            f"python3 remote_runner.py manifest.json; "
            f"rc=$?; "
            f"tar -czf results_back.tar.gz remote_results.json logs 2>/dev/null || true; "
            f"exit $rc"
        )
        p_run = subprocess.run(ssh_cmd(host_cfg, remote_exec))
        remote_rc = p_run.returncode

        # 4. Fetch run outputs and archive the exact source snapshot.
        local_run_dir.mkdir(parents=True, exist_ok=False)
        shutil.copy2(bundle_tgz, local_run_dir / "source_bundle.tar.gz")

        results_tgz = tmp_path / "results_back.tar.gz"
        print(f"[FETCH] Pulling logs -> {local_run_dir}")
        p_fetch = subprocess.run(
            scp_cmd(host_cfg, f"{ssh_target(host_cfg)}:{remote_run_dir}/results_back.tar.gz", str(results_tgz))
        )
        if p_fetch.returncode != 0:
            print("ERROR: failed to fetch remote logs", file=sys.stderr)
            return p_fetch.returncode

        with tarfile.open(results_tgz, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                target_name = Path(member.name).name
                dest = local_run_dir / target_name
                src_f = tf.extractfile(member)
                if src_f is not None:
                    dest.write_bytes(src_f.read())

    # 5. Verify fetched archive completeness & integrity
    remote_res_path = local_run_dir / "remote_results.json"
    if not remote_res_path.is_file():
        print(f"ERROR: remote_results.json missing in {local_run_dir}", file=sys.stderr)
        return 1

    remote_res = load_json(remote_res_path)
    verify_errors = verify_fetched_run(run_id, jobs, remote_res, local_run_dir)

    ginfo = git_info()
    run_meta = {
        "schema_version": 2,
        "run_id": run_id,
        "cli_args": _sanitize_cli_args(sys.argv[1:]),
        "git_commit": ginfo["commit"],
        "gemmini_dirty": ginfo["gemmini_dirty"],
        "source_bundle_sha256": bundle_sha256,
        "bundled_files_sha256": bundled_hashes,
        "remote_host": host_cfg["host_alias"],
        "remote_run_rel": f"runs/{run_id}",
        "remote_rc": remote_rc,
        "fetch_verify_errors": verify_errors,
    }
    (local_run_dir / "run_meta.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if verify_errors:
        print(f"\nLogs archived : {local_run_dir}")
        print(f"Source snap   : {local_run_dir / 'source_bundle.tar.gz'} (sha256={bundle_sha256[:16]}...)")
        print("ERROR: fetched archive verification failed; previous reports retained:", file=sys.stderr)
        for err in verify_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    records = remote_res.get("records", [])
    all_records_passed = (
        remote_rc == 0
        and bool(records)
        and all(r.get("status") == "PASS" for r in records)
    )
    effective_publish = publish_top_level and all_records_passed

    _, enriched = render_summary(
        run_id,
        host_cfg,
        cases_cfg,
        remote_res,
        local_run_dir,
        run_meta,
        publish_top_level=effective_publish,
    )
    print_console_table(enriched)
    print(f"\nLogs archived : {local_run_dir}")
    print(f"Source snap   : {local_run_dir / 'source_bundle.tar.gz'} (sha256={bundle_sha256[:16]}...)")
    if effective_publish:
        print(f"Summary report: {RESULTS_DIR / 'summary.md'}")
    elif publish_top_level and not all_records_passed:
        print(f"Run summary   : {local_run_dir / 'summary.md'}")
        print(
            f"WARNING: run did not pass completely (remote_rc={remote_rc}); "
            f"diagnostics saved in {local_run_dir}.",
            file=sys.stderr,
        )
    else:
        print(f"Run summary   : {local_run_dir / 'summary.md'}")
        print("This run is archived under run/log/cases/.")

    return remote_rc


if __name__ == "__main__":
    raise SystemExit(main())
