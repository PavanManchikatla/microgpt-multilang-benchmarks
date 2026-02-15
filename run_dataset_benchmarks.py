import argparse
import re
import shutil
import statistics
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "small_names.txt"
CPP_SRC = ROOT / "microgpt_bench.cpp"
CPP_BIN = ROOT / "microgpt_bench_cpp"
C_SRC = ROOT / "microgpt_bench.c"
C_BIN = ROOT / "microgpt_bench_c"
RUST_SRC = ROOT / "microgpt_bench.rs"
RUST_BIN = ROOT / "microgpt_bench_rust"
PY_SRC = ROOT / "microgpt_bench.py"
JS_SRC = ROOT / "microgpt_bench.mjs"

LINE_RE = re.compile(r"lang=(\S+)\s+steps=(\d+)\s+elapsed_sec=([0-9.]+)\s+checksum=([-0-9.]+)")


def run_cmd(cmd):
    out = subprocess.check_output(cmd, text=True, cwd=ROOT)
    line = out.strip().splitlines()[-1]
    m = LINE_RE.search(line)
    if not m:
        raise RuntimeError(f"Could not parse output: {line}")
    return {
        "lang": m.group(1),
        "steps": int(m.group(2)),
        "elapsed_sec": float(m.group(3)),
        "checksum": float(m.group(4)),
    }


def try_compile(name, cmd, skipped):
    try:
        subprocess.check_call(cmd, cwd=ROOT)
        return True
    except FileNotFoundError as e:
        skipped.append((name, f"compiler not found: {e.filename}"))
        return False
    except subprocess.CalledProcessError as e:
        skipped.append((name, f"compile failed (exit {e.returncode})"))
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--dataset", type=str, default=str(DATASET))
    args = parser.parse_args()

    dataset_path = str(Path(args.dataset).resolve())
    skipped = []
    targets = {}

    if shutil.which("python3") and PY_SRC.exists():
        targets["python"] = [
            "python3",
            str(PY_SRC),
            f"--steps={args.steps}",
            f"--seed={args.seed}",
            "--mode=dataset",
            f"--dataset={dataset_path}",
        ]
    else:
        skipped.append(("python", "python3 runtime not found"))

    if shutil.which("node") and JS_SRC.exists():
        targets["nodejs"] = [
            "node",
            str(JS_SRC),
            f"--steps={args.steps}",
            f"--seed={args.seed}",
            "--mode=dataset",
            f"--dataset={dataset_path}",
        ]
    else:
        skipped.append(("nodejs", "node runtime not found"))

    if C_SRC.exists():
        print("Compiling C benchmark...")
        if try_compile("c", ["clang", "-O3", "-std=c11", str(C_SRC), "-lm", "-o", str(C_BIN)], skipped):
            targets["c"] = [
                str(C_BIN),
                f"--steps={args.steps}",
                f"--seed={args.seed}",
                "--mode=dataset",
                f"--dataset={dataset_path}",
            ]
    else:
        skipped.append(("c", "source file missing"))

    if CPP_SRC.exists():
        print("Compiling C++ benchmark...")
        if try_compile("cpp", ["clang++", "-O3", "-std=c++17", str(CPP_SRC), "-o", str(CPP_BIN)], skipped):
            targets["cpp"] = [
                str(CPP_BIN),
                f"--steps={args.steps}",
                f"--seed={args.seed}",
                "--mode=dataset",
                f"--dataset={dataset_path}",
            ]
    else:
        skipped.append(("cpp", "source file missing"))

    if RUST_SRC.exists():
        if shutil.which("rustc"):
            print("Compiling Rust benchmark...")
            if try_compile("rust", ["rustc", "-O", str(RUST_SRC), "-o", str(RUST_BIN)], skipped):
                targets["rust"] = [
                    str(RUST_BIN),
                    f"--steps={args.steps}",
                    f"--seed={args.seed}",
                    "--mode=dataset",
                    f"--dataset={dataset_path}",
                ]
        else:
            skipped.append(("rust", "rustc not installed"))
    else:
        skipped.append(("rust", "source file missing"))

    if "python" not in targets:
        raise RuntimeError("python target is required as baseline but is unavailable")

    results = {}
    checksums = {}
    run_order = ["python", "nodejs", "c", "cpp", "rust"]

    for name in run_order:
        if name not in targets:
            continue
        cmd = targets[name]
        times = []
        print(f"Running {name} x{args.repeats}...")
        for _ in range(args.repeats):
            r = run_cmd(cmd)
            times.append(r["elapsed_sec"])
            checksums[name] = r["checksum"]
        results[name] = {
            "min": min(times),
            "mean": statistics.mean(times),
            "stdev": statistics.pstdev(times),
        }

    baseline = results["python"]["min"]

    print("\n=== Small Dataset Benchmark Results (lower is better) ===")
    print(f"dataset={dataset_path}")
    print(f"steps={args.steps}, repeats={args.repeats}, seed={args.seed}")
    print(f"{'language':<10} {'min_sec':>10} {'mean_sec':>10} {'stdev':>10} {'speedup_vs_py':>14} {'checksum':>14}")

    for name in run_order:
        if name not in results:
            continue
        r = results[name]
        speedup = baseline / r["min"]
        print(
            f"{name:<10} {r['min']:>10.6f} {r['mean']:>10.6f} {r['stdev']:>10.6f} {speedup:>14.2f} {checksums[name]:>14.6f}"
        )

    if skipped:
        print("\nSkipped targets:")
        for name, reason in skipped:
            print(f"- {name}: {reason}")


if __name__ == "__main__":
    main()
