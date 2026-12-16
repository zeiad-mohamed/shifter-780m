#!/usr/bin/env python3
"""Record this machine's kernel and engine speed, and compare two recordings.

The same SPIR-V runs on Linux (Mesa RADV) and Windows (AMD's driver), but each
driver compiles it with its own shader compiler, so equal speed has to be
measured, not assumed. Run this once per OS on the same machine:

    python tools/bench_parity.py --out results/parity-linux.json
    python tools/bench_parity.py --out results/parity-windows.json
    python tools/bench_parity.py --compare results/parity-linux.json results/parity-windows.json

The kernel microbenchmarks use synthetic data and need no model. Add
`--model M.gguf --ids-file ids.txt` (comma-separated token IDs, the same file
on both systems) to time real prefill and decode as well.
"""
import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = ".exe" if os.name == "nt" else ""

# name, binary, arguments (relative to the build directory), environment
KERNELS = [
    ("gemm (SQ/INT8 128x64)", "bench_gemm_vk", ["spv/gemm.spv"], {}),
    ("gemm_i8 (INT8 128x128)", "bench_gemm_vk", ["spv/gemm_i8.spv"], {"TM": "128", "SW": "2"}),
    ("moe (grouped expert GEMMs)", "bench_moe_vk", ["spv/gemm.spv"], {}),
    ("attn_fa (prefill FlashAttention)", "bench_fa", ["spv/attn_fa.spv"], {}),
    ("attn_dec (decode attention)", "bench_attn", ["gpu", "spv/attn_dec.spv"], {}),
]
# First figure on a line that carries one of these units is that line's metric.
METRIC = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(ms|us|s|TOPS|TFLOPS|GB/s|tok/s)(?![A-Za-z/])")
HIGHER_IS_BETTER = {"TOPS", "TFLOPS", "GB/s", "tok/s"}


def run(cmd, env=None, timeout=1800):
    full = dict(os.environ)
    full.update(env or {})
    try:
        p = subprocess.run(cmd, env=full, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, "", str(e)


def metrics(text):
    """{line with its numbers blanked: (value, unit)} for every line that has a metric."""
    out = {}
    for line in text.splitlines():
        m = METRIC.search(line)
        if not m:
            continue
        key = re.sub(r"[0-9]+(?:\.[0-9]+)?(?:e[-+]?[0-9]+)?", "#", line[:m.start()]).strip() or line.strip()
        n = 2
        base = key
        while key in out:  # repeated lines (chunk 0, chunk 1, ...) keep their order
            key = f"{base} [{n}]"
            n += 1
        out[key] = (float(m.group(1)), m.group(2))
    return out


def record(args):
    build = os.path.abspath(args.build)
    engine = os.path.join(build, "engine" + EXE)
    rec = {"system": f"{platform.system()} {platform.release()}", "sections": {}}

    code, out, err = run([engine, "--doctor", "--spv", os.path.join(build, "spv")])
    rec["doctor"] = out.strip() or err.strip()
    print(rec["doctor"], "\n")
    for line in out.splitlines():
        if line.startswith("device"):
            rec["device"] = line.split(None, 1)[1]
        if line.startswith("driver"):
            rec["driver"] = line.split(None, 1)[1]

    for name, binary, rel, env in KERNELS:
        cmd = [os.path.join(build, binary + EXE)] + [
            os.path.join(build, a) if a.endswith(".spv") else a for a in rel]
        samples, outputs, failed = {}, [], None
        for _ in range(max(1, args.repeat)):
            code, out, err = run(cmd, env)
            if code != 0:
                failed = (err.strip().splitlines() or [f"exit code {code} (0x{code & 0xFFFFFFFF:08X})"])[-1]
                break
            outputs.append(out)
            for key, (value, unit) in metrics(out).items():
                samples.setdefault(key, ([], unit))[0].append(value)
        if failed:
            rec["sections"][name] = {"error": failed}
            print(f"{name}: FAILED: {failed}")
            continue
        # The median shrugs off both a slow run and a single implausibly fast GPU timestamp.
        mid = {key: (statistics.median(values), unit) for key, (values, unit) in samples.items()}
        rec["sections"][name] = {"metrics": mid, "runs": len(outputs), "output": outputs[-1]}
        print(f"{name}: {len(mid)} figures, median of {len(outputs)} runs")

    if args.model and args.ids_file:
        with open(args.ids_file, "r", encoding="utf-8") as f:
            ids = f.read().strip()
        extra = args.engine_args.split() if args.engine_args else []
        cmd = [engine, "--model", args.model, "--ids", ids, "--prefill", "--gen", str(args.gen + 1)] + extra
        code, out, err = run(cmd, timeout=3600)
        sec = {}
        if code != 0:
            sec["error"] = (err.strip().splitlines() or [f"exit code {code}"])[-1]
        else:
            m = {}
            pf = re.search(r"^prefill (\d+) tokens ([0-9.]+) s \(([0-9.]+) tok/s\)", err, re.M)
            if pf:
                m[f"prefill {pf.group(1)} tokens"] = (float(pf.group(3)), "tok/s")
            # First generated token includes one-off costs; time the rest, as scripts/eval.sh does.
            ms = [float(x) for x in re.findall(r"^pos \d+\s+([0-9.]+) ms", err, re.M)][1:]
            if ms:
                m[f"decode after the prompt ({len(ms)} tokens)"] = (1000.0 * len(ms) / sum(ms), "tok/s")
            sec["metrics"] = m
        rec["sections"]["engine " + " ".join(extra)] = sec
        print(f"engine: {sec.get('error') or sec['metrics']}")
    elif args.model or args.ids_file:
        sys.exit("--model and --ids-file go together")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        print(f"\nwrote {args.out}")


def compare(a_path, b_path, tolerance):
    with open(a_path, encoding="utf-8") as f:
        a = json.load(f)
    with open(b_path, encoding="utf-8") as f:
        b = json.load(f)
    print(f"A  {a.get('system')}: {a.get('device')} / {a.get('driver')}")
    print(f"B  {b.get('system')}: {b.get('device')} / {b.get('driver')}")
    print("Speed of B relative to A (1.00 = equal, below 1 = B is slower)\n")
    slower = 0
    for name, sa in a["sections"].items():
        sb = b["sections"].get(name)
        print(name)
        if sb is None:
            print("    not recorded in B")
            continue
        if "error" in sa or "error" in sb:
            print(f"    A: {sa.get('error', 'ok')}\n    B: {sb.get('error', 'ok')}")
            slower += "error" in sb and "error" not in sa
            continue
        for key, (va, unit) in sa["metrics"].items():
            if key not in sb["metrics"]:
                continue
            vb = sb["metrics"][key][0]
            if va <= 0 or vb <= 0:
                continue
            rel = vb / va if unit in HIGHER_IS_BETTER else va / vb
            flag = ""
            if rel < 1.0 - tolerance:
                flag = "  <-- slower"
                slower += 1
            print(f"    {key[:56]:56s} {va:10.3f} -> {vb:10.3f} {unit:6s} {rel:5.2f}x{flag}")
    print(f"\n{slower} figure(s) more than {tolerance:.0%} slower in B")
    return 1 if slower else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default=os.path.join(HERE, "build"), help="build directory (engine, bench_*, spv/)")
    ap.add_argument("--out", help="write the recording to this JSON file")
    ap.add_argument("--model", help="checkpoint for an end-to-end prefill/decode timing")
    ap.add_argument("--ids-file", help="comma-separated prompt token IDs for --model")
    ap.add_argument("--repeat", type=int, default=5,
                    help="runs per kernel benchmark; each figure is the median (default 5)")
    ap.add_argument("--gen", type=int, default=128, help="tokens to decode after the prompt (default 128)")
    ap.add_argument("--engine-args", default="", help='extra engine flags, e.g. "--spec-k 3 --mtp-vocab 65536"')
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"), help="compare two recordings")
    ap.add_argument("--tolerance", type=float, default=0.05, help="slowdown that counts as slower (default 0.05)")
    args = ap.parse_args()
    if args.compare:
        sys.exit(compare(args.compare[0], args.compare[1], args.tolerance))
    record(args)


if __name__ == "__main__":
    main()
