# -*- coding: utf-8 -*-
"""Run CoralNPU mha/mla cases.

Compile intermediates stay in the Bazel output base:
  /home/pony/ref_hw_survey/bazel-coralnpu/execroot/_main/bazel-out/
    k8-fastbuild-ST-*/bin/examples/run_coral/<case>.{elf,bin,vmem}
The simulator binary is:
  .../k8-fastbuild/bin/tests/verilator_sim/vme_core_mini_axi_sim
  .../k8-fastbuild/bin/tests/verilator_sim/core_mini_axi_sim
Run logs, traces and charts are written under this directory's out/.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SURVEY = Path("/home/pony/ref_hw_survey")
CORAL = SURVEY / "repos" / "coralnpu"
GEN = CORAL / "examples" / "run_coral"
BAZEL_OUT = SURVEY / "bazel-coralnpu" / "execroot" / "_main" / "bazel-out"
NM = (SURVEY / "bazel-coralnpu/external/+coralnpu_deps_ext+toolchain_coralnpu_v2/bin/llvm-nm")
OBJDUMP = NM.parent / "llvm-objdump"
PEAK_MAC = 256
VTFMM = 0xF2881077

HERE = Path(__file__).resolve().parent
CASES = HERE / "cases"
OUT = HERE / "out"
RUNLOG = HERE / "run" / "log"

AH27 = (
    ["Q%d" % i for i in range(16)]
    + ["K%d" % i for i in range(16)]
    + ["V%d" % i for i in range(16)]
    + ["QK%d" % i for i in range(8)]
    + ["PV%d" % i for i in range(16)]
    + ["O%d" % i for i in range(16)]
)
MLA = (
    ["ckv%d" % i for i in range(2)]
    + ["kk%d" % i for i in range(4)]
    + ["vv%d" % i for i in range(4)]
    + ["cq%d" % i for i in range(2)]
    + ["qq%d" % i for i in range(4)]
    + ["qk%d" % i for i in range(2)]
    + ["pv%d" % i for i in range(4)]
)


def win_reexec():
    p = Path(__file__).resolve()
    drive = p.drive[0].lower()
    rest = p.as_posix().split(":", 1)[1]
    wsl = "/mnt/%s%s" % (drive, rest)
    raise SystemExit(subprocess.call(["wsl", "-e", "python3", wsl] + sys.argv[1:]))


def env():
    e = os.environ.copy()
    for k in (
        "WSL_PAC_URL", "http_proxy", "https_proxy", "HTTP_PROXY",
        "HTTPS_PROXY", "ALL_PROXY", "all_proxy",
    ):
        e.pop(k, None)
    e["JAVA_HOME"] = str(SURVEY / "tools" / "jdk")
    e["PATH"] = ":".join([
        str(SURVEY / "tools" / "clang-root" / "usr" / "bin"),
        "/usr/bin",
        str(SURVEY / "tools" / "jdk" / "bin"),
        str(SURVEY / "tools" / "bin"),
        e.get("PATH", ""),
    ])
    e["BAZELISK_BASE_URL"] = (
        "https://ghfast.top/https://github.com/bazelbuild/bazel/releases/download"
    )
    return e


def newest(pattern):
    hits = [p for p in BAZEL_OUT.glob(pattern) if p.is_file() and "runfiles" not in str(p)]
    if not hits:
        return None
    hits.sort(key=lambda p: p.stat().st_mtime)
    return hits[-1]


HIGHMEM = {
    "ah27_mha_prefill": 1024,
    "ah33_mha_decode": 1024,
}


def rule_text(name):
    dtcm = HIGHMEM.get(name, 32)
    extra = ""
    if dtcm != 32:
        extra = (
            "    itcm_size_kbytes = %d,\n"
            "    dtcm_size_kbytes = %d,\n" % (dtcm, dtcm)
        )
    return (
        "coralnpu_v2_binary(\n"
        '    name = "%s",\n'
        '    srcs = ["%s.c", "coral_host.c", "coral_host.h", "coral_vec.h", "coral_vme.h", "cw_int.h"],\n'
        "    stack_size_bytes = 4096,\n"
        "%s)\n" % (name, name, extra)
    )


def ensure_rule(name):
    build = GEN / "BUILD.bazel"
    text = build.read_text(encoding="utf-8") if build.is_file() else (
        'load("//rules:coralnpu_v2.bzl", "coralnpu_v2_binary")\n'
    )
    block = rule_text(name)
    pat = re.compile(
        r'coralnpu_v2_binary\(\s*\n\s*name = "%s",.*?\n\)\n' % re.escape(name),
        re.S,
    )
    if pat.search(text):
        text = pat.sub(block, text, count=1)
    else:
        text = text.rstrip() + "\n\n" + block
    build.write_text(text, encoding="utf-8")


def case_names():
    names = []
    for p in CASES.glob("*.c"):
        twin = False
        for suf in ("_scalar", "_vec", "_tensor"):
            if p.stem.endswith(suf):
                base = p.stem[: -len(suf)]
                if (CASES / (base + ".c")).is_file():
                    twin = True
        if twin:
            continue
        names.append(p.stem)
    return sorted(names)


def source_for(name, arc):
    if arc == "scalar":
        twin = CASES / (name + "_scalar.c")
        if twin.is_file():
            return twin
    if arc == "vector":
        twin = CASES / (name + "_vec.c")
        if twin.is_file():
            return twin
    if arc == "tensor":
        twin = CASES / (name + "_tensor.c")
        if twin.is_file():
            return twin
    return CASES / (name + ".c")


def stage(name, header="coral_vec.h", src=None):
    srcp = Path(src) if src else CASES / (name + ".c")
    if not srcp.is_file():
        raise SystemExit("no case " + name)
    GEN.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(srcp, GEN / (name + ".c"))
    hdr = CASES / header
    if hdr.is_file():
        shutil.copyfile(hdr, GEN / "coral_vec.h")
    vme = CASES / "coral_vme.h"
    if vme.is_file():
        shutil.copyfile(vme, GEN / "coral_vme.h")
    ensure_rule(name)
    return srcp.read_bytes()


def bazel(names, log, extra=None):
    cmd = [
        str(SURVEY / "tools" / "bin" / "bazelisk"),
        "--host_jvm_args=-Djava.net.useSystemProxies=false",
        "--output_base=" + str(SURVEY / "bazel-coralnpu"),
        "build",
        "--experimental_downloader_config=" + str(SURVEY / "tools" / "bazel-downloader.cfg"),
        "--jobs=2",
        "--copt=-Ithird_party/local_lz4/include",
        "--linkopt=-Lthird_party/local_lz4/lib",
        "--linkopt=-Wl,-rpath," + str(CORAL / "third_party/local_lz4/lib"),
    ] + list(extra or []) + ["//examples/run_coral:" + n for n in names]
    with log.open("w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, cwd=str(CORAL), env=env(), stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


def sim_bin(tensor, highmem):
    if highmem:
        name = "vme_core_mini_highmem_axi_sim"
    else:
        name = "vme_core_mini_axi_sim"
    hit = newest("k8-fastbuild/bin/tests/verilator_sim/" + name)
    if hit is None:
        raise SystemExit("missing simulator " + name)
    return hit


def run_sim(name, tensor, highmem, trace_path, do_trace=True, sim=None, timeout=None, cycles=None):
    elf = newest("**/examples/run_coral/%s.elf" % name)
    if elf is None:
        raise SystemExit("missing elf " + name)
    cmd = [str(sim or sim_bin(tensor, highmem)), "--binary", str(elf)]
    if cycles:
        cmd.append("--cycles=%d" % cycles)
    if do_trace:
        cmd.append("--instr_trace")
    with trace_path.open("w", encoding="utf-8", errors="replace") as f:
        try:
            p = subprocess.run(
                cmd, cwd=str(CORAL), env=env(),
                stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            f.write("\nTIMEOUT\n")
            return 124, elf
    return p.returncode, elf


def guest_text(trace: Path):
    lines = []
    with trace.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("CYCLE,"):
                break
            lines.append(line)
    return "".join(lines)


def dut_cycles(text):
    m = re.search(r"cycle dut[:= ]+(\d+)", text)
    if m:
        return int(m.group(1))
    m = re.search(r"cycle out0:\s*(\d+)", text)
    if m:
        return int(m.group(1))
    m = re.search(r"\bcycles=(\d+)", text)
    if m:
        return int(m.group(1))
    m = re.search(r"\btotal (\d+)", text)
    if m:
        return int(m.group(1))
    return 0


def passed(text, rc):
    if rc != 0:
        return False
    if re.search(r"\bFAIL\b", text):
        return False
    return "PASS" in text or "tohost_val==1" in text or "tohost_val == 1" in text


def symbols(elf):
    p = subprocess.run([str(NM), "-n", str(elf)], capture_output=True, text=True)
    rows = []
    for line in p.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] in ("T", "t"):
            rows.append((int(parts[0], 16), parts[2]))
    rows.sort()
    return rows


LOAD_MNEM = re.compile(
    r"\b(lb|lh|lw|lbu|lhu|flw|fld|vle\d+\.v|vlse\d+\.v|vluxei\d+\.v|vloxei\d+\.v)\b"
)


def dump_pcs(elf):
    p = subprocess.run(
        [str(OBJDUMP), "-d", str(elf)], capture_output=True, text=True
    )
    mac, loads = set(), set()
    for line in p.stdout.splitlines():
        m = re.match(r"\s*([0-9a-f]+):", line)
        if not m:
            continue
        pc = int(m.group(1), 16)
        flat = line.replace(" ", "")
        if "f2881077" in flat:
            mac.add(pc)
        if LOAD_MNEM.search(line):
            loads.add(pc)
    return mac, loads


def containing(rows, pc):
    lo, hi = 0, len(rows) - 1
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if rows[mid][0] <= pc:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        return None
    start, name = rows[best]
    end = rows[best + 1][0] if best + 1 < len(rows) else start + 0x10000
    if start <= pc < end:
        return name
    return None


TRACKED = re.compile(
    r"^(tensor|vector|scalar)_(b\d+|qk|pv|scale|max|exp|norm|q|k|v|o)$"
)


def lane_of(name):
    m = TRACKED.match(name)
    return m.group(1) if m else None


def batch_of(name):
    m = re.search(r"_b(\d+)$", name)
    return int(m.group(1)) if m else 0


def op_name(case, raw, index):
    if case.startswith("ah27_mha_pipe") and index < len(AH27):
        return AH27[index]
    if case.startswith("ah28_mla") and index < len(MLA):
        return MLA[index]
    return raw[7:] if raw.startswith("tensor_") else raw


def walk(trace, rows, mac_pcs, load_pcs):
    start_of = {}
    for addr, name in rows:
        start_of.setdefault(name, addr)
    spans = []
    open_span = None
    vtfmm = 0
    last_cycle = None
    retire = {"tensor": 0, "vector": 0, "scalar": 0, "ld": 0}
    stall = {"data": 0, "insn": 0}

    def close(at):
        nonlocal open_span
        if open_span and at is not None and at >= open_span["start"]:
            open_span["end"] = at
            spans.append(open_span)
        open_span = None

    with trace.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line[:1].isdigit():
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue
            try:
                cyc = int(parts[0])
                pc = int(parts[1], 16)
            except ValueError:
                continue
            if last_cycle == cyc:
                continue
            gap = 0 if last_cycle is None else cyc - last_cycle - 1
            name = containing(rows, pc) or ""
            lane = lane_of(name) if name else None
            is_mac = pc in mac_pcs
            is_load = pc in load_pcs
            if gap > 0:
                if is_load:
                    stall["data"] += gap
                else:
                    stall["insn"] += gap
            if is_load:
                retire["ld"] += 1
            if is_mac:
                vtfmm += 1
                retire["tensor"] += 1
            elif lane == "tensor":
                retire["tensor"] += 1
            elif lane == "vector":
                retire["vector"] += 1
            elif lane == "scalar":
                retire["scalar"] += 1
            is_entry = lane is not None and pc == start_of.get(name)
            if is_entry:
                close(last_cycle)
                open_span = {
                    "name": name,
                    "lane": lane,
                    "batch": batch_of(name),
                    "start": cyc,
                    "end": cyc,
                }
            elif open_span is not None:
                open_span["end"] = cyc
            last_cycle = cyc
    close(last_cycle)
    return spans, vtfmm, retire, stall


def clip_outliers(spans):
    by = {}
    for s in spans:
        by.setdefault(s["name"], []).append(s["end"] - s["start"] + 1)
    for s in spans:
        widths = sorted(by[s["name"]])
        if len(widths) < 3:
            continue
        med = widths[len(widths) // 2]
        width = s["end"] - s["start"] + 1
        if med > 0 and width > med * 3:
            s["end"] = s["start"] + med - 1
    return spans


def tone(label):
    u = label.upper()
    if u.startswith("QK") or u.startswith("QK"):
        return "#e09a3d"
    if u.startswith("PV"):
        return "#8a5a2b"
    if u.startswith("QQ") or u.startswith("Q"):
        return "#2f8f57"
    if u.startswith("KK") or u.startswith("K"):
        return "#3b6fd8"
    if u.startswith("VV") or u.startswith("V"):
        return "#7a5af5"
    if u.startswith("O"):
        return "#c4a035"
    if u.startswith("CKV") or u.startswith("CQ"):
        return "#3d9a5f"
    return "#5c6b73"


LANE_COLOR = {"tensor": "#2f8f57", "vector": "#7a5af5", "scalar": "#3b6fd8", "ld": "#e07a3d"}


def esc(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def svg_chart(title, subtitle, lanes, spans, color_of):
    if not spans:
        body = '<p>%s</p>' % esc(subtitle)
    else:
        lo = min(s["start"] for s in spans)
        hi = max(s["end"] for s in spans)
        span = max(1, hi - lo)
        width = 1100
        left = 90
        top = 36
        row_h = 28
        plot_w = width - left - 20
        height = top + row_h * len(lanes) + 28
        parts = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d">' % (width, height),
            '<text x="12" y="20" font-size="14" font-family="sans-serif">%s</text>' % esc(title),
        ]
        y_of = {name: top + i * row_h for i, name in enumerate(lanes)}
        for name in lanes:
            y = y_of[name]
            parts.append(
                '<text x="8" y="%d" font-size="12" font-family="sans-serif">%s</text>'
                % (y + 16, esc(name))
            )
            parts.append(
                '<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#ddd"/>'
                % (left, y + row_h - 4, left + plot_w, y + row_h - 4)
            )
        for s in spans:
            if s["lane"] not in y_of:
                continue
            x = left + (s["start"] - lo) * plot_w / span
            w = max(1.0, (s["end"] - s["start"] + 1) * plot_w / span)
            y = y_of[s["lane"]] + 4
            parts.append(
                '<rect x="%.1f" y="%d" width="%.1f" height="16" fill="%s"><title>%s %d-%d</title></rect>'
                % (x, y, w, color_of(s), esc(s.get("label", s["lane"])), s["start"], s["end"])
            )
            if w > 36 and s.get("label"):
                parts.append(
                    '<text x="%.1f" y="%d" font-size="10" font-family="sans-serif" fill="#fff">%s</text>'
                    % (x + 2, y + 12, esc(s["label"]))
                )
        parts.append(
            '<text x="%d" y="%d" font-size="11" font-family="sans-serif" fill="#555">%d</text>'
            % (left, height - 8, lo)
        )
        parts.append(
            '<text x="%d" y="%d" font-size="11" font-family="sans-serif" fill="#555" text-anchor="end">%d</text>'
            % (left + plot_w, height - 8, hi)
        )
        parts.append("</svg>")
        body = "\n".join(parts)
    html = (
        "<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>%s</title></head><body>\n"
        "<p>%s</p>\n%s\n</body></html>\n"
    ) % (esc(title), esc(subtitle), body)
    return html


def write_utf8(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def analyze(case, elf, trace, guest, do_e2e, do_tensor):
    rows = symbols(elf)
    mac_pcs, load_pcs = dump_pcs(elf)
    spans, vtfmm, retire, stall = walk(trace, rows, mac_pcs, load_pcs)
    spans = clip_outliers(spans)
    per_batch = {}
    for s in spans:
        if s["lane"] != "tensor":
            continue
        per_batch.setdefault(s["batch"], 0)
        s["label"] = op_name(case, s["name"], per_batch[s["batch"]])
        per_batch[s["batch"]] += 1
    if case == "ah27_mha_svt":
        ti = 0
        for s in spans:
            if s["lane"] != "tensor":
                continue
            s["batch"] = ti // len(AH27)
            s["label"] = AH27[ti % len(AH27)]
            ti += 1
    dut = dut_cycles(guest)
    mac = vtfmm * 2
    ops = mac * 2
    util = (mac / (PEAK_MAC * dut)) if dut else 0.0
    lines = [
        "case %s" % case,
        "dut %d" % dut,
        "vtfmm %d" % vtfmm,
        "mac %d" % mac,
        "ops %d" % ops,
        "mac_per_cycle %.6f" % ((mac / dut) if dut else 0.0),
        "op_per_cycle %.6f" % ((ops / dut) if dut else 0.0),
        "util_vs_%dmac %.6f%%" % (PEAK_MAC, util * 100.0),
        "retire tensor %d vector %d scalar %d" % (
            retire["tensor"], retire["vector"], retire["scalar"]
        ),
        "stall_before_load %d stall_before_other %d" % (stall["data"], stall["insn"]),
        "tensor_launches %d" % sum(1 for s in spans if s["lane"] == "tensor"),
    ]
    text = "\n".join(lines) + "\n"
    write_utf8(OUT / (case + "-util.txt"), text)
    sub = "dut %d  vtfmm %d  MAC %d  util %.4f%% of %d MAC/cycle" % (
        dut, vtfmm, mac, util * 100.0, PEAK_MAC
    )
    if do_e2e:
        lanes = [n for n in ("tensor", "vector", "scalar") if any(s["lane"] == n for s in spans)]
        chart_spans = []
        for s in spans:
            item = dict(s)
            item["label"] = str(s["batch"])
            chart_spans.append(item)
        html = svg_chart(
            case + " e2e",
            sub,
            lanes or ["scalar"],
            chart_spans,
            lambda s: LANE_COLOR.get(s["lane"], "#888"),
        )
        write_utf8(OUT / (case + "-e2e.html"), html)
    if do_tensor:
        batch0 = [s for s in spans if s["lane"] == "tensor" and s["batch"] == 0]
        for s in batch0:
            s["lane"] = "tensor"
        note = sub if batch0 else sub + "  no tensor launch in batch 0"
        html = svg_chart(
            case + " tensor batch 0",
            note,
            ["tensor"],
            batch0,
            lambda s: tone(s.get("label", "")),
        )
        write_utf8(OUT / (case + "-tensor.html"), html)
    return {
        "dut": dut,
        "vtfmm": vtfmm,
        "mac": mac,
        "util": util,
        "stall_data": stall["data"],
        "stall_insn": stall["insn"],
        "launches": sum(1 for s in spans if s["lane"] == "tensor"),
    }


def one(name, do_e2e, do_tensor):
    blob = stage(name)
    tensor = (
        b"vtfmm" in blob or b"riscv_vector.h" in blob or b"coral_vec.h" in blob
        or b"0xf2881077" in blob
    )
    OUT.mkdir(parents=True, exist_ok=True)
    blog = OUT / (name + "-build.log")
    rc = bazel([name], blog)
    if rc != 0:
        return {"case": name, "pass": False, "note": "build fail"}
    trace = OUT / (name + "-trace.log")
    highmem = name in HIGHMEM
    src, elf = run_sim(name, tensor, highmem, trace)
    guest = guest_text(trace)
    ok = passed(guest, src)
    write_utf8(OUT / (name + ".log"), guest + ("SIM_EXIT %d\n" % src))
    stats = {}
    if do_e2e or do_tensor:
        stats = analyze(name, elf, trace, guest, do_e2e, do_tensor)
    row = {"case": name, "pass": ok, "note": "PASS" if ok else "FAIL"}
    row.update(stats)
    return row


def archive(rows, stamp):
    dest = RUNLOG / stamp
    dest.mkdir(parents=True, exist_ok=True)
    summary = []
    for row in rows:
        name = row["case"]
        summary.append(
            "%s %s dut=%s mac=%s util=%s launches=%s"
            % (
                name,
                row["note"],
                row.get("dut", "-"),
                row.get("mac", "-"),
                ("%.4f%%" % (row["util"] * 100.0)) if "util" in row else "-",
                row.get("launches", "-"),
            )
        )
        for suffix in (".log", "-util.txt", "-e2e.html", "-tensor.html", "-build.log"):
            src = OUT / (name + suffix)
            if src.is_file():
                shutil.copy2(src, dest / src.name)
    write_utf8(dest / "summary.txt", "\n".join(summary) + "\n")
    return dest


# Output counts for net_throughput = cycle_dut / outputs. Unit: cycles per output.
OUTPUTS = {
    "ah01_ew_add": 64,
    "ah02_scaling": 64,
    "ah03_ew_silu": 64,
    "ah04_swiglu": 64,
    "ah05_reduce": 32,
    "ah06_argmax": 8,
    "ah08_rmsnorm": 256,
    "ah10_transpose": 1024,
    "ah11_rope": 1024,
    "ah12_causal_mask": 256,
    "ah13_gather": 2048,
    "ah14_index_add": 256,
    "ah15_gemv": 16,
    "ah16_gemm": 64,
    "ah17_maxpool2d": 16,
    "ah18_safety_softmax": 64,
    "ah18_delta": 8,
    "ah22_gaussian": 64,
    "ah23_convolution": 32,
    "ah24_bp": 256,
    "ah25_flatten_attn": 4,
    "ah25_flash_attn": 4,
    "ah25_dot": 4,
    "ah25_mac": 4,
    "ah25_attn": 4,
    "ah26_kvcache": 2,
    "ah26_kvcache_attn": 2,
    "ah27_mha_prefill": 256,
    "ah27_mha_scalar": 128,
    "ah27_mha_svt": 128,
    "ah27_mha_pipe": 128,
    "ah27_mha_pipe_rr": 128,
    "ah07_cumsum": 4,
    "ah09_rewards": 2,
    "ah19_online_softmax": 4,
    "ah20_topk": 2,
    "ah21_turboquant": 2,
    "ah28_mla_pipe": 32,
    "ah29_mhc": 8,
    "ah30_engram": 3,
    "ah31_block_scale": 4,
    "ah32_kv_page": 2,
    "ah33_mha_decode": 32,
}

SIM_NAME = {
    "scalar": "core_mini_axi_sim",
    "vector": "rvv_core_mini_axi_sim",
    "tensor": "vme_core_mini_axi_sim",
}


def highmem_sim_name(arc):
    return {
        "scalar": "core_mini_highmem_axi_sim",
        "vector": "rvv_core_mini_highmem_axi_sim",
        "tensor": "vme_core_mini_highmem_axi_sim",
    }[arc]


def hw_block(name, blob, arc):
    high = name in HIGHMEM
    tensor = b"0xf2881077" in blob or b"vtfmm" in blob
    rvv = b"__riscv_" in blob or b"riscv_vector.h" in blob
    if arc == "scalar":
        if high and newest("k8-fastbuild/bin/tests/verilator_sim/" + highmem_sim_name(arc)) is None:
            return "no scalar highmem model (ITCM 8KB)"
        if tensor or rvv:
            return "source contains RVV or vtfmm; a compile flag cannot remove those instructions"
        return ""
    if arc == "vector":
        if high and newest("k8-fastbuild/bin/tests/verilator_sim/" + highmem_sim_name(arc)) is None:
            return "no rvv highmem model"
        if tensor:
            return "vtfmm traps on rvv_core_mini"
        return ""
    if high:
        return ""
    return ""


def arc_sim(arc, highmem):
    if highmem:
        name = highmem_sim_name(arc)
        hit = newest("k8-fastbuild/bin/tests/verilator_sim/" + name)
        if hit is None:
            raise SystemExit("missing simulator " + name)
        return hit
    hit = newest("k8-fastbuild/bin/tests/verilator_sim/" + SIM_NAME[arc])
    if hit is None:
        raise SystemExit("missing simulator " + SIM_NAME[arc])
    return hit


def throughput_cell(dut, outputs, note):
    """cycles/output when the run has both a cycle count and an output count."""
    if dut and outputs:
        return "%.4g" % (dut / float(outputs))
    text = note or ""
    if "RVV or vtfmm" in text or "compile flag cannot" in text:
        return "需改代码"
    if "highmem" in text:
        return "无大内存模型"
    if "vtfmm traps" in text:
        return "vtfmm不可跑"
    if dut and not outputs:
        return "无输出个数"
    return "-"


def throughput_pair(dut, outputs, note):
    """Display text and the numeric cycles/output, when both exist."""
    if dut and outputs:
        value = dut / float(outputs)
        return "%.4g" % value, value
    return throughput_cell(dut, outputs, note), None


def with_speedup(cell, value, base):
    """Append how many times faster this cell is than base. Smaller cycles are faster."""
    if value is None or not base:
        return cell
    return "%s(%.1fx)" % (cell, base / value)


def write_throughput_table(dest: Path, names):
    """用例名 | 标量吞吐 | 向量吞吐(vs scalar) | 张量吞吐(vs vector)."""
    lines = [
        "# 三套硬件净吞吐",
        "",
        "单位是周期/输出（cycle_dut / outputs）。数值越小越快。",
        "括号里是加速比：向量相对标量，张量相对向量。大于 1 表示这一列更快。",
        "计时区间是各用例里的 kernel 调用。",
        "",
        "| 用例名 | 标量吞吐 | 向量吞吐(vs scalar) | 张量吞吐(vs vector) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in names:
        cells = []
        values = []
        for arc in ("scalar", "vector", "tensor"):
            logp = dest / arc / (name + ".log")
            if not logp.is_file():
                cells.append("-")
                values.append(None)
                continue
            text = logp.read_text(encoding="utf-8", errors="replace")
            if text.startswith("SKIP"):
                cell, value = throughput_pair(None, OUTPUTS.get(name), text)
            else:
                ok = passed(text, 0)
                dut = dut_cycles(text) if ok else None
                cell, value = throughput_pair(dut, OUTPUTS.get(name), "PASS" if ok else "FAIL")
            cells.append(cell)
            values.append(value)
        cells[1] = with_speedup(cells[1], values[1], values[0])
        cells[2] = with_speedup(cells[2], values[2], values[1])
        lines.append("| %s | %s | %s | %s |" % (name, cells[0], cells[1], cells[2]))
    lines += [
        "",
        "## 部署",
        "",
        "- 标量：有 RVV 或 vtfmm 的用例用 cases/<用例>_scalar.c，其余用原 .c。"
        "头文件 cases/coral_scalar.h。"
        "编译选项 -march=rv32imf_zicsr_zifencei_zbb 和 -fno-tree-vectorize。"
        "仿真 core_mini_axi_sim。",
        "- 向量：四个 vtfmm 用例用 cases/<用例>_vec.c，里面是长度 2 的 vfmacc。"
        "其余用原 .c 的 RVV。没有额外编译选项。仿真 rvv_core_mini_axi_sim。",
        "- 张量：ah24_bp 用 cases/ah24_bp_tensor.c，一条 vtfmm 做外积。"
        "ah15、ah16、ah23 的 A 沿 K 连续，RVV 直接广播；vtfmm 要的是沿 M 的一列，每个 K 都要收集，这几个形状上更慢，所以张量模型仍跑向量程序。"
        "四个 1x2 的 vtfmm 用例仍是原来的调度。"
        "仿真 vme_core_mini_axi_sim。"
        "ah27_mha_prefill、ah33_mha_decode 要 1024KB。"
        "标量和向量的对应模型是 core_mini_highmem_axi_sim、rvv_core_mini_highmem_axi_sim。",
        "",
        "「需改代码」表示源码含 RVV 或 vtfmm，编译选项去不掉这些指令。",
        "「无大内存模型」表示该硬件没有 1024KB ITCM/DTCM 的仿真模型。",
        "「vtfmm不可跑」表示 rvv 模型执行 vtfmm 会陷入。",
        "「无输出个数」表示日志里有 cycle dut，但该用例没有输出个数，不能除出吞吐。",
        "",
    ]
    text = "\n".join(lines) + "\n"
    path = dest / "table.md"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    print("table", path)
    return path


def perf_regression():
    names = case_names()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = RUNLOG / stamp
    rows = {n: {"case": n} for n in names}
    note = {
        "scalar": (
            "code: coral_scalar.h (scalar bodies). "
            "copt: -fno-tree-vectorize and -march=rv32imf_zicsr_zifencei_zbb "
            "(drop zve32f; -fno-tree-vectorize alone still emits vsetvli for copies). "
            "sim: core_mini_axi_sim."
        ),
        "vector": (
            "code: coral_vec.h and RVV intrinsics in the .c. "
            "copt: none (march already has zve32f). sim: rvv_core_mini_axi_sim."
        ),
        "tensor": (
            "highest throughput on this model is the vector program. "
            "vtfmm is a hand rewrite and is slower on these shapes. "
            "copt: none. sim: vme_core_mini_axi_sim"
            " (highmem: vme_core_mini_highmem_axi_sim)."
        ),
    }
    for arc in ("vector", "tensor", "scalar"):
        adir = dest / arc
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "deploy.txt").write_text(note[arc] + "\n", encoding="utf-8")
        runnable = []
        for name in names:
            blob = source_for(name, arc).read_bytes()
            why = hw_block(name, blob, arc)
            if why:
                rows[name][arc] = {"pass": False, "dut": None, "note": why}
                (adir / (name + ".log")).write_text("SKIP " + why + "\n", encoding="utf-8")
            else:
                runnable.append(name)
        if arc == "scalar":
            for name in runnable:
                stage(name, "coral_scalar.h", source_for(name, "scalar"))
            blog = adir / "build.log"
            if runnable and bazel(
                runnable,
                blog,
                [
                    "--copt=-fno-tree-vectorize",
                    "--copt=-march=rv32imf_zicsr_zifencei_zbb",
                ],
            ) != 0:
                for name in runnable:
                    rows[name][arc] = {"pass": False, "dut": None, "note": "build fail"}
                continue
        else:
            missing = []
            for n in runnable:
                src = source_for(n, arc)
                elf = newest("**/examples/run_coral/%s.elf" % n)
                if elf is None or src.name.endswith("_vec.c"):
                    missing.append(n)
            if missing:
                for name in missing:
                    stage(name, "coral_vec.h", source_for(name, "vector"))
                if bazel(missing, adir / "build.log") != 0:
                    for name in missing:
                        rows[name][arc] = {"pass": False, "dut": None, "note": "build fail"}
                        runnable = [n for n in runnable if n not in missing]
        for name in runnable:
            if arc in rows[name] and rows[name][arc].get("note") == "build fail":
                continue
            logp = adir / (name + ".log")
            if arc == "tensor":
                src = source_for(name, "tensor")
                old = OUT / (name + ".log")
                if (
                    src.name == name + ".c"
                    and old.is_file()
                    and (CASES / (name + ".c")).is_file()
                    and (CASES / (name + ".c")).stat().st_mtime <= old.stat().st_mtime
                ):
                    text = old.read_text(encoding="utf-8", errors="replace")
                    if "cycle dut" in text and "FAIL" not in text and "PASS" in text:
                        logp.write_text(text, encoding="utf-8")
                        dut = dut_cycles(text)
                        rows[name][arc] = {"pass": True, "dut": dut, "note": "reused vme log"}
                        print("REUSE", arc, name, dut, flush=True)
                        continue
            print("SIM", arc, name, flush=True)
            t0 = time.time()
            try:
                rc, _elf = run_sim(
                    name, False, name in HIGHMEM, logp, False, arc_sim(arc, name in HIGHMEM)
                )
            except SystemExit as ex:
                rows[name][arc] = {"pass": False, "dut": None, "note": str(ex)}
                continue
            text = logp.read_text(encoding="utf-8", errors="replace")
            ok = passed(text, rc)
            dut = dut_cycles(text) if ok else None
            rows[name][arc] = {
                "pass": ok,
                "dut": dut,
                "note": "PASS" if ok else "FAIL",
                "seconds": int(time.time() - t0),
            }
            print(arc, name, rows[name][arc], flush=True)
    lines = [
        "# CoralNPU hardware performance",
        "",
        "net_throughput = cycle_dut / outputs, unit cycles/output.",
        "The timed region is the kernel call in each case.",
        "",
        "| case | outputs | scalar dut | scalar net | vector dut | vector net | tensor dut | tensor net | scalar note | vector note | tensor note |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    def cell(arc_row, kind):
        if not arc_row:
            return "-"
        if kind == "dut":
            return "-" if arc_row.get("dut") is None else str(arc_row["dut"])
        return arc_row.get("note") or "-"

    def net(arc_row, n):
        if not arc_row or not arc_row.get("dut") or not n:
            return "-"
        return "%.4g" % (arc_row["dut"] / float(n))

    for name in names:
        n = OUTPUTS.get(name)
        r = rows[name]
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (
                name,
                "-" if n is None else str(n),
                cell(r.get("scalar"), "dut"),
                net(r.get("scalar"), n),
                cell(r.get("vector"), "dut"),
                net(r.get("vector"), n),
                cell(r.get("tensor"), "dut"),
                net(r.get("tensor"), n),
                cell(r.get("scalar"), "note"),
                cell(r.get("vector"), "note"),
                cell(r.get("tensor"), "note"),
            )
        )
    lines += [
        "",
        "## deploy",
        "",
        "- scalar: " + note["scalar"],
        "- vector: " + note["vector"],
        "- tensor: " + note["tensor"],
        "",
        "Cases whose .c contains __riscv_ or vtfmm are not rebuilt as scalar.",
        "A compile flag does not delete those instructions.",
        "ah22_gaussian fits the 32KB model after the libm polynomials.",
        "ah27_mha_prefill and ah33_mha_decode need 1024KB memories.",
        "Only the vme highmem model provides that.",
        "",
    ]
    text = "\n".join(lines) + "\n"
    (dest / "compare.md").write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    write_throughput_table(dest, names)
    print("archive", dest)
    return dest


def refresh_variants():
    """Resim only the new scalar twins, the RVV mac twins, and the smaller ah22."""
    base = RUNLOG / "20261129-215844"
    if not (base / "scalar").is_dir():
        raise SystemExit("missing base log " + str(base))
    dest = RUNLOG / time.strftime("%Y%m%d-%H%M%S")
    shutil.copytree(base, dest)
    vec = [
        "ah22_gaussian",
        "ah27_mha_svt",
        "ah27_mha_pipe",
        "ah27_mha_pipe_rr",
        "ah28_mla_pipe",
    ]
    scalar = sorted(n for n in case_names() if (CASES / (n + "_scalar.c")).is_file())
    if "ah22_gaussian" not in scalar:
        scalar.append("ah22_gaussian")
    copts = [
        "--copt=-fno-tree-vectorize",
        "--copt=-march=rv32imf_zicsr_zifencei_zbb",
    ]
    for name in vec:
        stage(name, "coral_vec.h", source_for(name, "vector"))
    blog = dest / "vector" / "build.log"
    if bazel(vec, blog) != 0:
        raise SystemExit("vector build failed, see " + str(blog))
    for name in vec:
        sim_logged(name, "vector", dest)
    # ah22 has no tensor instruction. Sim it on vme before the scalar rebuild
    # overwrites the elf. The four vtfmm tensor logs stay the copied vme runs.
    sim_logged("ah22_gaussian", "tensor", dest)
    for name in scalar:
        stage(name, "coral_scalar.h", source_for(name, "scalar"))
    blog = dest / "scalar" / "build.log"
    if bazel(scalar, blog, copts) != 0:
        raise SystemExit("scalar build failed, see " + str(blog))
    for name in scalar:
        sim_logged(name, "scalar", dest)
    write_throughput_table(dest, case_names())
    print("archive", dest)


def sim_logged(name, arc, dest):
    logp = dest / arc / (name + ".log")
    print("SIM", arc, name, flush=True)
    rc, _elf = run_sim(
        name, False, name in HIGHMEM, logp, False, arc_sim(arc, name in HIGHMEM)
    )
    text = logp.read_text(encoding="utf-8", errors="replace")
    ok = passed(text, rc)
    dut = dut_cycles(text) if ok else None
    print(arc, name, "PASS" if ok else "FAIL", dut, flush=True)
    return ok


def opt_cases():
    """Resim short-vector fixes and the vtfmm outer-product matrix cases."""
    base = RUNLOG / "20261202-215711"
    if not (base / "scalar").is_dir():
        raise SystemExit("missing base log " + str(base))
    dest = RUNLOG / time.strftime("%Y%m%d-%H%M%S")
    shutil.copytree(base, dest)
    vec = [
        "ah17_maxpool2d",
        "ah25_dot",
        "ah25_mac",
        "ah26_kvcache",
        "ah26_kvcache_attn",
        "ah27_mha_svt",
        "ah27_mha_pipe",
        "ah27_mha_pipe_rr",
        "ah28_mla_pipe",
    ]
    ten = ["ah24_bp"]
    if vec:
        for name in vec:
            stage(name, "coral_vec.h", source_for(name, "vector"))
        blog = dest / "vector" / "build-opt.log"
        if bazel(vec, blog) != 0:
            raise SystemExit("vector build failed, see " + str(blog))
        for name in vec:
            sim_logged(name, "vector", dest)
    for name in ten:
        stage(name, "coral_vec.h", source_for(name, "tensor"))
    blog = dest / "tensor" / "build-opt.log"
    if bazel(ten, blog) != 0:
        raise SystemExit("tensor build failed, see " + str(blog))
    for name in ten:
        sim_logged(name, "tensor", dest)
    write_throughput_table(dest, case_names())
    print("archive", dest)


def highmem_fill():
    """Sim prefill and decode on the 1024KB scalar and vector models."""
    base = RUNLOG / "20261202-215711"
    if not (base / "scalar").is_dir():
        raise SystemExit("missing base log " + str(base))
    names = ["ah27_mha_prefill", "ah33_mha_decode"]
    dest = RUNLOG / time.strftime("%Y%m%d-%H%M%S")
    shutil.copytree(base, dest)
    copts = [
        "--copt=-fno-tree-vectorize",
        "--copt=-march=rv32imf_zicsr_zifencei_zbb",
    ]
    for name in names:
        stage(name, "coral_vec.h", source_for(name, "vector"))
    blog = dest / "vector" / "build-highmem.log"
    if bazel(names, blog) != 0:
        raise SystemExit("vector highmem build failed, see " + str(blog))
    for name in names:
        sim_logged(name, "vector", dest)
    for name in names:
        stage(name, "coral_scalar.h", source_for(name, "scalar"))
    blog = dest / "scalar" / "build-highmem.log"
    if bazel(names, blog, copts) != 0:
        raise SystemExit("scalar highmem build failed, see " + str(blog))
    for name in names:
        sim_logged(name, "scalar", dest)
    write_throughput_table(dest, case_names())
    print("archive", dest)


APP_DIR = CASES / "app"
APP_GROUPS = ("l1", "case_world")


def decode_text(raw):
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def app_candidates():
    root = HERE.parent.parent.parent / "app"
    found = []
    skipped = []
    for group in APP_GROUPS:
        base = root / group
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.c")):
            if "bak" in path.parts:
                continue
            rel = path.relative_to(root).as_posix()
            raw = path.read_bytes()
            if path.name == "cw_int_selftest.c":
                skipped.append((rel, "calls the other kernels and its text does not fit 8KB ITCM"))
                continue
            if b"int main" not in raw:
                skipped.append((rel, "no main"))
                continue
            if b"math.h" in raw or b"intrin.h" in raw or b"<time.h>" in raw:
                skipped.append((rel, "host float or libc time"))
                continue
            found.append(path)
    return found, skipped


def prepare_app_sources():
    APP_DIR.mkdir(parents=True, exist_ok=True)
    root = HERE.parent.parent.parent / "app"
    perf = (
        "#ifndef PERF_MONITOR_H\n"
        "#define PERF_MONITOR_H\n"
        "#include \"coral_host.h\"\n"
        "#endif\n"
    )
    (APP_DIR / "perf_monitor.h").write_text(perf, encoding="utf-8")
    for header in ("cw_int.h", "cw_cordic.h"):
        src = root / "case_world" / "0_src" / header
        text = decode_text(src.read_bytes())
        if header == "cw_int.h" and "coral_host.h" not in text:
            text = text.replace(
                "#define CW_INT_H\n",
                "#define CW_INT_H\n#include \"coral_host.h\"\n",
                1,
            )
        (APP_DIR / header).write_text(text, encoding="utf-8")
    paths, skipped = app_candidates()
    names = []
    for path in paths:
        text = decode_text(path.read_bytes())
        text = text.replace(
            '#include "../../../sw/design/cpu/perf_monitor.h"',
            '#include "perf_monitor.h"',
        )
        if path.name == "cw24_BatchNorm.c":
            text = "#define BN_SELFTEST 1\n" + text
        dest = APP_DIR / (path.stem + ".c")
        dest.write_text(text, encoding="utf-8")
        names.append(path.stem)
    return names, skipped


def ensure_app_rule(name):
    build = GEN / "BUILD.bazel"
    text = build.read_text(encoding="utf-8") if build.is_file() else (
        'load("//rules:coralnpu_v2.bzl", "coralnpu_v2_binary")\n'
    )
    block = (
        "coralnpu_v2_binary(\n"
        '    name = "%s",\n'
        '    srcs = ["%s.c", "coral_host.c", "coral_host.h", '
        '"coral_vec.h", "coral_vme.h", "cw_int.h", "cw_cordic.h", "perf_monitor.h"],\n'
        "    stack_size_bytes = 4096,\n"
        '    heap_size = "2K",\n'
        ")\n" % (name, name)
    )
    pat = re.compile(
        r'coralnpu_v2_binary\(\s*\n\s*name = "%s",.*?\n\)\n' % re.escape(name),
        re.S,
    )
    if pat.search(text):
        text = pat.sub(block, text, count=1)
    else:
        text = text.rstrip() + "\n\n" + block
    build.write_text(text, encoding="utf-8")


def stage_app(names, arc="scalar"):
    GEN.mkdir(parents=True, exist_ok=True)
    for header in ("coral_vec.h", "coral_vme.h"):
        src = CASES / header
        if src.is_file():
            shutil.copyfile(src, GEN / header)
    for header in ("perf_monitor.h", "cw_int.h", "cw_cordic.h"):
        shutil.copyfile(APP_DIR / header, GEN / header)
    for name in names:
        src = APP_DIR / (name + ".c")
        if arc != "scalar":
            twin = APP_DIR / (name + "_vec.c")
            if twin.is_file():
                src = twin
        shutil.copyfile(src, GEN / (name + ".c"))
        ensure_app_rule(name)


def bazel_keep(names, log, extra):
    pending = list(names)
    dropped = {}
    while pending:
        if bazel(pending, log, extra) == 0:
            return pending, dropped
        text = log.read_text(encoding="utf-8", errors="replace")
        bad = []
        for name in pending:
            if re.search(r"run_coral/%s\.(?:c|elf)\b" % re.escape(name), text):
                bad.append(name)
        if not bad:
            snippet = "\n".join(text.splitlines()[-30:])
            for name in pending:
                dropped[name] = "build fail"
            (log.parent / "build-tail.txt").write_text(snippet, encoding="utf-8")
            return [], dropped
        for name in bad:
            dropped[name] = "build fail"
            pending.remove(name)
    return [], dropped


def app_result_label(rows):
    labels = []
    for arc in ("scalar", "vector", "tensor"):
        row = rows.get(arc) or {}
        if row.get("pass"):
            continue
        labels.append(arc + " " + (row.get("note") or "FAIL"))
    if not labels:
        return "PASS"
    return "; ".join(labels)


def write_app_table(dest, names, rows):
    lines = [
        "# l1 与 case_world 三套硬件",
        "",
        "格子是自测里 kernel 的周期。数值越小越快。",
        "括号是加速比：向量相对标量，张量相对向量。大于 1 表示这一列更快。",
        "标量关闭自动向量化。向量和张量使用同一份源码，向量模型允许编译器发出 RVV。",
        "这些用例没有 vtfmm，张量模型执行的是向量那一份程序。",
        "",
        "| 用例名 | 结果 | 标量周期 | 向量周期(vs scalar) | 张量周期(vs vector) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name in names:
        row = rows[name]
        vals = []
        cells = []
        for arc in ("scalar", "vector", "tensor"):
            item = row.get(arc) or {}
            dut = item.get("dut") if item.get("pass") else None
            vals.append(dut)
            cells.append("-" if not dut else str(dut))
        cells[1] = with_speedup(cells[1], vals[1], vals[0])
        cells[2] = with_speedup(cells[2], vals[2], vals[1])
        lines.append("| %s | %s | %s | %s | %s |" % (
            name, app_result_label(row), cells[0], cells[1], cells[2],
        ))
    lines += [
        "",
        "## 部署",
        "",
        "- 源码来自 app/l1 和 app/case_world，跳过 bak。没有 main、或依赖 math.h 的浮点宿主不在这张表里。",
        "- 拷贝在 cases/app。相对路径的 perf_monitor.h 改成同目录头文件，周期计数来自 coral_host.h。",
        "- 标量：-march=rv32imf_zicsr_zifencei_zbb -fno-tree-vectorize -Wno-error=format，仿真 core_mini_axi_sim。",
        "- 这份工具链里 int32_t 是 long，自测用 %d 打印 int32_t，所以关掉 format 的 -Werror。",
        "- 向量：默认 march（含 zve32f）。有 cases/app/<名>_vec.c 时用这份 RVV 内核，仿真 rvv_core_mini_axi_sim。",
        "- 张量：同一份 ELF，仿真 vme_core_mini_axi_sim。",
        "- cw13_dgeev 指令段超出 8KB ITCM 672 字节，这一例用 -Os 才放得下。",
        "- cw_int_selftest 要链接其它内核，文本也放不进 8KB，不单独跑。",
        "- 堆 2KB，在 DTCM。仿真周期上限 2000000。",
        "",
    ]
    text = "\n".join(lines) + "\n"
    path = dest / "table.md"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    print("table", path)
    return path


def app_regression():
    names, skipped = prepare_app_sources()
    if not names:
        raise SystemExit("no app cases")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = RUNLOG / stamp
    rows = {n: {} for n in names}
    scalar_copt = [
        "--copt=-fno-tree-vectorize",
        "--copt=-march=rv32imf_zicsr_zifencei_zbb",
        "--copt=-Wno-error=format",
    ]
    vector_copt = ["--copt=-Wno-error=format"]
    plan = (
        ("scalar", scalar_copt),
        ("vector", vector_copt),
        ("tensor", None),
    )
    built = {"scalar": [], "vector": []}
    for arc, copts in plan:
        adir = dest / arc
        adir.mkdir(parents=True, exist_ok=True)
        if arc == "tensor":
            runnable = list(built["vector"])
        else:
            stage_app(names, arc)
            normal = [n for n in names if n != "cw13_dgeev"]
            runnable, dropped = bazel_keep(normal, adir / "build.log", copts)
            if "cw13_dgeev" in names:
                ok, drop_os = bazel_keep(
                    ["cw13_dgeev"], adir / "build-os.log", copts + ["--copt=-Os"]
                )
                runnable.extend(ok)
                dropped.update(drop_os)
            built[arc] = runnable
            for name, why in dropped.items():
                rows[name][arc] = {"pass": False, "dut": None, "note": why}
                (adir / (name + ".log")).write_text("SKIP " + why + "\n", encoding="utf-8")
        for name in names:
            if name not in runnable:
                if arc == "tensor" and name not in rows[name]:
                    rows[name][arc] = {"pass": False, "dut": None, "note": "no vector elf"}
                continue
            if rows[name].get(arc, {}).get("note") == "build fail":
                continue
            logp = adir / (name + ".log")
            print("SIM", arc, name, flush=True)
            t0 = time.time()
            try:
                rc, _elf = run_sim(
                    name, False, False, logp, False,
                    arc_sim(arc, False), timeout=120, cycles=2000000,
                )
            except SystemExit as ex:
                rows[name][arc] = {"pass": False, "dut": None, "note": str(ex)}
                continue
            text = logp.read_text(encoding="utf-8", errors="replace")
            ok = passed(text, rc)
            dut = dut_cycles(text) if ok else None
            note = "PASS" if ok else "FAIL"
            if "TIMEOUT" in text:
                note = "TIMEOUT"
                ok = False
            if 'loop limit' in text:
                note = "cycle cap"
                ok = False
            rows[name][arc] = {
                "pass": ok,
                "dut": dut,
                "note": note,
                "seconds": int(time.time() - t0),
            }
            print(arc, name, rows[name][arc], flush=True)
    skip_lines = ["# skipped", ""]
    for rel, why in skipped:
        skip_lines.append("- %s: %s" % (rel, why))
    (dest / "skipped.md").write_bytes(b"\xef\xbb\xbf" + ("\n".join(skip_lines) + "\n").encode("utf-8"))
    write_app_table(dest, names, rows)
    print("archive", dest)
    return dest


def main():
    if os.name == "nt":
        win_reexec()
    ap = argparse.ArgumentParser()
    ap.add_argument("-case", default="")
    ap.add_argument("-regression", action="store_true")
    ap.add_argument("-analysis_e2e", action="store_true")
    ap.add_argument("-analysis_tensor", action="store_true")
    ap.add_argument("-perf", action="store_true")
    ap.add_argument("-perf_table", action="store_true")
    ap.add_argument("-refresh", action="store_true")
    ap.add_argument("-opt", action="store_true")
    ap.add_argument("-highmem", action="store_true")
    ap.add_argument("-app", action="store_true")
    args = ap.parse_args()
    if args.app:
        app_regression()
        return
    if args.highmem:
        highmem_fill()
        return
    if args.opt:
        opt_cases()
        return
    if args.refresh:
        refresh_variants()
        return
    if args.perf_table:
        dirs = sorted(
            p for p in RUNLOG.iterdir() if p.is_dir() and (p / "scalar").is_dir()
        )
        if not dirs:
            raise SystemExit("no perf log under run/log")
        write_throughput_table(dirs[-1], case_names())
        return
    if args.perf:
        perf_regression()
        return
    if args.regression:
        names = case_names()
    elif args.case:
        names = [args.case]
    else:
        raise SystemExit("need -case NAME or -regression")
    print("bazel intermediates:", BAZEL_OUT)
    print("run out:", OUT)
    rows = []
    for name in names:
        print("RUN", name, flush=True)
        t0 = time.time()
        row = one(name, args.analysis_e2e, args.analysis_tensor)
        row["seconds"] = int(time.time() - t0)
        rows.append(row)
        print(row, flush=True)
    if args.regression:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dest = archive(rows, stamp)
        print("archive", dest)
    failed = [r["case"] for r in rows if not r["pass"]]
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
