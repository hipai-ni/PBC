#!/usr/bin/env python3
"""Render a Gemmini supplemental benchmark report from the registry and run logs."""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import quote

RUN_DIR = Path(__file__).resolve().parents[1]
PEAK_MACS_PER_CYCLE = 256
SIM_BIN_SHA256 = "719bd95a3f47fe779cb94a5041def849e932753910a1c1c6c607d7ad69e36d3d"
PHASE_FIELDS = {
    "resident": (
        ("PHASE_PACK_AND_MVIN_CYCLES",), ("PHASE_ONCHIP_CYCLES",), ("PHASE_MVOUT_AND_RESTORE_CYCLES",),
    ),
    "matrix_call": (
        ("PHASE_INPUT_PREP_CYCLES", "BP_INPUT_PREP_CYCLES"), ("PHASE_INVOKE_TO_COMPLETE_CYCLES",),
        ("PHASE_OUTPUT_RESTORE_CYCLES", "BP_OUTPUT_RECOVER_CYCLES"),
    ),
}
FIELD = re.compile(r"^([A-Z][A-Z0-9_]*)=(.*)$")
MATRIX_CALL = re.compile(r"^MATRIX_CALL launch=(\d+) cycles=(\d+) mac=(\d+)$")


def registry(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 2:
        raise ValueError(f"{path}: expected schema_version 2")
    cases = {}
    for case in data["cases"]:
        key, scope, count = case["id"], case["timing_scope"], case["work_count"]
        if key in cases or scope not in PHASE_FIELDS:
            raise ValueError(f"{path}: duplicate case or invalid timing_scope for {key}")
        if "rocc" not in case["modes"] or type(count) is not int or count < 1:
            raise ValueError(f"{path}: {key} needs RoCC mode and positive work_count")
        if scope == "matrix_call" and case["work_unit"] != "MAC":
            raise ValueError(f"{path}: {key} matrix_call requires an effective MAC count")
        cases[key] = case
    return cases


def measured(log, result, case):
    raw = log.read_bytes()
    if hashlib.sha256(raw).hexdigest() != result.get("log_sha256"):
        raise ValueError("simulation log SHA-256 does not match the archive")
    lines = raw.decode("utf-8", errors="replace").splitlines()
    begin, end = "GEMMINI_REPORT_BEGIN", "GEMMINI_REPORT_END"
    if lines.count(begin) != 1 or lines.count(end) != 1:
        raise ValueError("expected one complete Gemmini report")
    start, stop = lines.index(begin), lines.index(end)
    if start >= stop or "GEMMINI_CASE_PASS" not in lines[stop + 1:] or "GEMMINI_CASE_FAIL" in lines:
        raise ValueError("expected a PASS marker after the report")
    fields = dict(match.groups() for line in lines[start + 1:stop] if (match := FIELD.fullmatch(line)))
    expected = (("CASE_ID", case["id"]), ("MODE", "gemmini_rocc"),
                ("STATUS", "PASS"), ("MISMATCH", "0"), ("NAN_OR_INF", "0"))
    if any(fields.get(key) != value for key, value in expected):
        raise ValueError("PASS marker, case, mode or output check disagrees")
    if fields.get("SCALE") != case["scale_desc"] or result.get("cflags") != case.get("cflags", []):
        raise ValueError("measured scale or build flags disagree with the registry; rerun this case")
    work, cycles, e2e = (int(fields[key]) for key in ("WORK_COUNT", "CYCLES", "E2E_CYCLES"))
    unit = fields["WORK_UNIT"]
    if (unit, work) != (case["work_unit"], case["work_count"]):
        raise ValueError("effective work count or unit disagrees with registry")
    if (unit, work, cycles, e2e) != tuple(result[key] for key in
                                          ("work_unit", "work_count", "cycles", "e2e_cycles")):
        raise ValueError("logged work or cycles disagree with runner result")
    scope = case["timing_scope"]
    diagnostics = dict(match.groups() for line in lines[:start] + lines[stop + 1:] if (match := FIELD.fullmatch(line)))
    phases = []
    for aliases in PHASE_FIELDS[scope]:
        values = {int(part[key]) for key in aliases for part in (fields, diagnostics) if key in part}
        if len(values) > 1 or any(value < 0 for value in values):
            raise ValueError(f"invalid phase data in {' / '.join(aliases)}")
        phases.append(next(iter(values), None))
    prep, middle, restore = phases
    if not 0 < cycles <= e2e or ((scope == "resident" or middle is not None) and middle != cycles):
        raise ValueError("invalid or conflicting measured cycles")
    if prep is not None and restore is not None and prep + cycles + restore != e2e:
        raise ValueError("recorded phases do not add up to E2E cycles")
    calls = [tuple(map(int, match.groups())) for line in lines if (match := MATRIX_CALL.fullmatch(line))]
    if calls and (scope != "matrix_call"
                  or [i for i, _, _ in calls] != list(range(1, len(calls) + 1))
                  or any(c <= 0 or w <= 0 for _, c, w in calls)
                  or sum(c for _, c, _ in calls) != cycles or sum(w for _, _, w in calls) != work):
        raise ValueError("MATRIX_CALL records disagree with CYCLES or WORK_COUNT")
    return prep, cycles, restore


def read_runs(root, selected, cases):
    dirs = ({(root / name).resolve() for name in selected} if selected else
            {file.parent for file in root.glob("*/remote_results.json")})
    latest = {}
    for directory in sorted(dirs):
        batch = json.loads((directory / "remote_results.json").read_text(encoding="utf-8"))
        if batch.get("build_only"):
            continue
        run = batch["run_id"]
        known_peak = batch.get("sim_bin_sha256") == SIM_BIN_SHA256
        seen_cases = set()
        for result in batch["records"]:
            key = result["case_id"]
            if key not in cases or result["mode"] != "rocc":
                continue
            if key in seen_cases:
                raise ValueError(f"{run}/{key}: duplicate RoCC result")
            seen_cases.add(key)
            log = directory / Path(result["sim_log"]).name if result.get("sim_log") else None
            if key not in latest or run > latest[key][0]:
                latest[key] = run, log, result, known_peak
    passes, failures = {}, {}
    for key, (run, log, result, known_peak) in latest.items():
        if result["status"] != "PASS":
            failures[key] = run, log, result["status"]
            continue
        try:
            if log is None:
                raise ValueError("runner PASS has no simulation log")
            passes[key] = run, log, measured(log, result, cases[key]), known_peak
        except (ValueError, KeyError, OSError) as error:
            raise ValueError(f"{run}/{key}: {error}") from error
    if not passes and not failures:
        raise ValueError(f"{root}: no registered RoCC benchmark results")
    return passes, failures


def render(cases, passes, failures, destination):
    def source(run, log):
        if log and log.is_file():
            link = quote(Path(os.path.relpath(log, destination)).as_posix())
            return f"[{run}]({link})"
        return f"`{run}`"

    baseline = quote(Path(os.path.relpath(RUN_DIR / "log" / "summary.md", destination)).as_posix())
    lines = ["# Gemmini 补测归一化", "",
             f"已通过 {len(passes)} / {len(cases)} 个规格。", "",
             "片上驻留区间从搬入完成到批末 fence；`拍/单位` 为 256 PE 阵列原始拍数除以有效工作量，"
             "`PE·拍/单位 (×256 PE)` 按 16×16=256 个阵列 PE 折算（对矩阵算子等价于驻留 `1/MFU`；"
             f"非矩阵算子请以 [实测汇总]({baseline}) 中 Rocket 单标量核 `核·拍/项` 作为单核基线，避免拿未乘核数的阵列拍数直接对照单核指标）。"
             "矩阵调用区间包含发令、DMA、阵列计算和等待，已核定仿真器按 `1/MFU = 调用拍数 × 256 MAC/拍 ÷ 有效 MAC` 归一。"
             "分段未记录或仿真器峰值未核定时，相应栏显示为 —。", ""]
    for scope, title, columns in (
        ("resident", "片上驻留", "规格 | 有效工作量 | 准备拍 | 驻留拍 | 恢复拍 | 拍/单位 | PE·拍/单位 (×256 PE)"),
        ("matrix_call", "矩阵调用", "规格 | 有效 MAC | 准备拍 | 调用拍 | 恢复拍 | MAC/拍 | 1/MFU"),
    ):
        lines.extend([f"## {title}", "", f"| 用例 | {columns} | 批次 |",
                      "|" + "|".join(["---"] * (columns.count("|") + 3)) + "|"])
        for key, case in cases.items():
            if case["timing_scope"] != scope or key not in passes:
                continue
            run, log, phases, known_peak = passes[key]
            count = case["work_count"]
            prep, cycles, restore = ("—" if item is None else f"{item:,}" for item in phases)
            if scope == "resident":
                pe_norm = f"{phases[1] * PEAK_MACS_PER_CYCLE / count:.6g}" if known_peak else "—"
                rate = f"{phases[1] / count:.6g} | {pe_norm}"
            else:
                inverse_mfu = f"{phases[1] * PEAK_MACS_PER_CYCLE / count:.6g}" if known_peak else "—"
                rate = f"{count / phases[1]:.6g} | {inverse_mfu}"
            work = f"{count:,} {case['work_unit']}" if scope == "resident" else f"{count:,}"
            scale = case["scale_desc"].replace("|", r"\|").replace("\n", " ")
            lines.append(f"| `{key}` | {scale} | {work} | {prep} | {cycles} | {restore} | {rate} | {source(run, log)} |")
        lines.append("")
    unresolved = [key for key in cases if key in failures and key not in passes]
    if unresolved:
        lines.extend(["## 未通过", ""])
        for key in unresolved:
            run, log, status = failures[key]
            lines.append(f"- `{key}` {status} · {source(run, log)}")
        lines.append("")
    pending = [key for key in cases if key not in passes and key not in failures]
    if pending:
        lines.extend(["## 暂无实测归档", "", "、".join(f"`{key}`" for key in pending) + "。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=RUN_DIR / "configs" / "benchmarks.json")
    parser.add_argument("--logs", type=Path, default=RUN_DIR / "log" / "cases")
    parser.add_argument("--run", action="append", default=[], help="run ID or absolute directory")
    parser.add_argument("--case", action="append", default=[], help="registered case ID")
    parser.add_argument("--output", type=Path, help="Markdown destination (default: stdout)")
    args = parser.parse_args()
    try:
        cases = registry(args.registry)
        if args.case:
            cases = {key: cases[key] for key in args.case}
        passes, failures = read_runs(args.logs, args.run, cases)
        destination = args.output.resolve().parent if args.output else Path.cwd()
        report = render(cases, passes, failures, destination)
        if args.output:
            args.output.write_text(report, encoding="utf-8")
        else:
            sys.stdout.write(report)
    except (KeyError, ValueError, OSError, TypeError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
