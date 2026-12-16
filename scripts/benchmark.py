"""Latency, throughput and peak memory of app.model.predict, with random weights.

    python scripts/benchmark.py                 # results/latency.json
    python scripts/benchmark.py --plot          # and docs/images/latency.png (needs matplotlib)
    python scripts/benchmark.py --plot-only     # redraw the figure from results/latency.json

Measures the model path the service runs per request (preprocess, forward pass, class histogram;
no HTTP, no mask PNG) for the default model, deeplabv3_resnet50, with a random-weights checkpoint
loaded through WEIGHTS_PATH, so nothing is downloaded. Speed does not depend on the weights.

Every configuration runs in a fresh process, so its peak RSS is that of one service process:
  - MAX_IMAGE_SIDE 256, 512, 768 and 1024 at concurrency 1;
  - concurrency 1, 2 and 4 (that many threads calling predict, MAX_CONCURRENT_INFERENCES set to
    match) at MAX_IMAGE_SIDE 512;
each on the CPU in eager mode, on the CPU with TORCHSCRIPT=true, and on Apple's MPS when it is
available. The modes take turns at each setting, so a change in the machine's load during the run
hits them alike. The input is a 1600 x 1200 image, so every side limit downscales it. Each thread
makes WARMUP calls that are not timed, then REQUESTS timed ones (BENCH_REQUESTS, default 10).
Latency is the wall time of one predict call; throughput is all timed calls over the wall time of
the timed phase.

On MPS, the service runs one forward pass at a time (app.model.SERIAL_DEVICES). mps_without_lock
records why: the concurrency settings run again UNLOCKED_ATTEMPTS times each with that lock
removed, and each attempt's outcome is kept (finished, crashed, or hung past UNLOCKED_TIMEOUT_S).

The machine's load average is recorded before and after: other processes slow every number down.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SIDES = (256, 512, 768, 1024)
CONCURRENCY = (1, 2, 4)
CONCURRENCY_SIDE = 512
WARMUP = 2
REQUESTS = int(os.environ.get("BENCH_REQUESTS", "10"))  # timed calls per thread
INPUT_SIZE = (1600, 1200)
WORKER_TIMEOUT_S = 1800
UNLOCKED_ATTEMPTS = 3
UNLOCKED_TIMEOUT_S = 180


def _percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (numpy's default method)."""
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (
        peak / 2**20 if sys.platform == "darwin" else peak / 2**10
    )  # bytes on macOS, KiB on Linux


def worker(device: str, concurrency: int) -> dict:
    """One configuration; MAX_IMAGE_SIDE, MAX_CONCURRENT_INFERENCES, TORCHSCRIPT and WEIGHTS_PATH
    come from the environment, as in the service."""
    import numpy as np
    import torch
    from PIL import Image

    from app import model as model_module

    model_module.select_device = lambda: torch.device(device)
    if os.environ.get("BENCH_WITHOUT_SERIAL_LOCK") == "1":
        model_module._serial_forward = contextlib.nullcontext()
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (INPUT_SIZE[1], INPUT_SIZE[0], 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    load_start = time.perf_counter()
    model = model_module.get_model()
    load_s = time.perf_counter() - load_start
    latencies: list[float] = []
    lock = threading.Lock()
    barrier = threading.Barrier(concurrency + 1)

    def run() -> None:
        for _ in range(WARMUP):
            model_module.predict(image)
        barrier.wait()
        for _ in range(REQUESTS):
            start = time.perf_counter()
            model_module.predict(image)
            with lock:
                latencies.append((time.perf_counter() - start) * 1000)

    threads = [threading.Thread(target=run) for _ in range(concurrency)]
    for t in threads:
        t.start()
    barrier.wait()  # every thread has warmed up: the timed phase starts now
    started = time.perf_counter()
    for t in threads:
        t.join()
    wall = time.perf_counter() - started
    tensor, size = model_module._preprocess(image)
    return {
        "device": device,
        "mode": "torchscript" if isinstance(model, torch.jit.ScriptModule) else "eager",
        "max_image_side": model_module.MAX_SIDE,
        "concurrency": concurrency,
        "inference_size": list(size),
        "requests": len(latencies),
        "p50_ms": round(_percentile(latencies, 0.5), 1),
        "p95_ms": round(_percentile(latencies, 0.95), 1),
        "throughput_per_s": round(len(latencies) / wall, 2),
        "peak_rss_mb": round(_peak_rss_mb(), 0),
        "load_s": round(load_s, 2),
        "torch_threads": torch.get_num_threads(),
    }


def agreement() -> dict:
    """Eager against TorchScript on the CPU, both in one process, on a 384 x 512 input (the
    inference size at MAX_IMAGE_SIDE 512): largest logit difference, share of equal class labels,
    and the forward-pass time of each, taking turns call by call (WARMUP calls each first, then
    REQUESTS timed calls each), so a change in load during the measurement hits both alike."""
    import torch

    from app import model as model_module

    torch.manual_seed(0)
    model_module.select_device = lambda: torch.device("cpu")
    eager = model_module.get_model()
    compiled = model_module.to_torchscript(eager)
    x = torch.randn(1, 3, 384, 512)
    times: dict[str, list[float]] = {"eager": [], "torchscript": []}
    with torch.inference_mode():
        a, b = eager(x)["out"], compiled(x)["out"]
        for _ in range(WARMUP):
            eager(x), compiled(x)
        for _ in range(REQUESTS):
            for name, m in (("eager", eager), ("torchscript", compiled)):
                start = time.perf_counter()
                m(x)
                times[name].append((time.perf_counter() - start) * 1000)
    p50 = {name: _percentile(t, 0.5) for name, t in times.items()}
    return {
        "input_shape": list(x.shape),
        "max_abs_logit_diff": float((a - b).abs().max()),
        "same_label_share": float((a.argmax(1) == b.argmax(1)).float().mean()),
        "forward_p50_ms": {name: round(v, 1) for name, v in p50.items()},
        "eager_over_torchscript": round(p50["eager"] / p50["torchscript"], 2),
        "torch_threads": torch.get_num_threads(),
    }


def configurations(mps: bool) -> list[tuple[str, bool, int, int]]:
    """(device, torchscript, max_image_side, concurrency) in run order: the modes take turns."""
    modes = [("cpu", False), ("cpu", True)] + ([("mps", False)] if mps else [])
    out = [(d, ts, side, 1) for side in SIDES for d, ts in modes]
    out += [(d, ts, CONCURRENCY_SIDE, c) for c in CONCURRENCY if c > 1 for d, ts in modes]
    return out


def _run(args: list[str], env: dict, timeout_s: float = WORKER_TIMEOUT_S) -> dict:
    """Run one worker; a worker that dies (e.g. a crash in the MPS backend) or hangs gives that
    outcome instead of numbers, and the run goes on."""
    try:
        out = subprocess.run(
            [sys.executable, __file__, *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"failed": f"no result after {timeout_s:g} s (killed)"}
    if out.returncode:
        return {"failed": f"exit status {out.returncode}", "stderr_tail": out.stderr[-300:]}
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default=str(ROOT / "results" / "latency.json"))
    ap.add_argument("--plot", action="store_true", help="also draw docs/images/latency.png")
    ap.add_argument("--plot-only", action="store_true", help="only redraw the figure from --out")
    ap.add_argument("--worker", nargs=2, metavar=("DEVICE", "CONCURRENCY"), help=argparse.SUPPRESS)
    ap.add_argument("--agreement", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker[0], int(args.worker[1]))))
        return
    if args.agreement:
        print(json.dumps(agreement()))
        return
    if args.plot_only:
        print(
            plot(json.loads(Path(args.out).read_text()), ROOT / "docs" / "images" / "latency.png")
        )
        return

    import torch
    import torchvision

    with tempfile.TemporaryDirectory() as tmp:
        weights = str(Path(tmp) / "random.pth")
        base = {k: v for k, v in os.environ.items() if k not in ("MODEL_NAME", "NUM_CLASSES")}
        base.update(WEIGHTS_PATH=weights, CLASS_NAMES="", PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "random_weights.py"), weights],
            env={k: v for k, v in base.items() if k != "WEIGHTS_PATH"},
            check=True,
            capture_output=True,
        )
        mps = torch.backends.mps.is_available()
        results = {
            "what": "app.model.predict on a 1600 x 1200 input, deeplabv3_resnet50, random weights",
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "python": platform.python_version(),
            "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores",
            "warmup_calls_per_thread": WARMUP,
            "timed_calls_per_thread": REQUESTS,
            "load_average_before": [round(x, 2) for x in os.getloadavg()],
            "torchscript_agreement": _run(["--agreement"], dict(base, TORCHSCRIPT="false")),
            "configs": [],
        }
        for device, ts, side, conc in configurations(mps):
            env = dict(
                base,
                MAX_IMAGE_SIDE=str(side),
                MAX_CONCURRENT_INFERENCES=str(conc),
                TORCHSCRIPT="true" if ts else "false",
            )
            row = _run(["--worker", device, str(conc)], env)
            if "failed" in row:
                row = {
                    "device": device,
                    "mode": "torchscript" if ts else "eager",
                    "max_image_side": side,
                    "concurrency": conc,
                    **row,
                }
            print(json.dumps(row), flush=True)
            results["configs"].append(row)
        if mps:
            results["mps_without_lock"] = []
            for conc in CONCURRENCY[1:]:
                for attempt in range(1, UNLOCKED_ATTEMPTS + 1):
                    env = dict(
                        base,
                        MAX_IMAGE_SIDE=str(CONCURRENCY_SIDE),
                        MAX_CONCURRENT_INFERENCES=str(conc),
                        TORCHSCRIPT="false",
                        BENCH_WITHOUT_SERIAL_LOCK="1",
                    )
                    row = _run(["--worker", "mps", str(conc)], env, UNLOCKED_TIMEOUT_S)
                    outcome = row.get("failed", "finished")
                    print(json.dumps({"mps_without_lock": conc, "outcome": outcome}), flush=True)
                    results["mps_without_lock"].append(
                        {"concurrency": conc, "attempt": attempt, "outcome": outcome}
                        | (
                            {"throughput_per_s": row["throughput_per_s"]}
                            if "failed" not in row
                            else {}
                        )
                    )
        results["load_average_after"] = [round(x, 2) for x in os.getloadavg()]
    Path(args.out).write_text(json.dumps(results, indent=1) + "\n")
    print(args.out)
    if args.plot:
        print(plot(results, ROOT / "docs" / "images" / "latency.png"))


def unlocked_summary(results: dict) -> str:
    """One line on mps_without_lock, e.g. "concurrency 2: 1 of 3 finished, 2 of 3 hung; ..."."""
    parts = []
    for conc in sorted({r["concurrency"] for r in results.get("mps_without_lock", [])}):
        rows = [r for r in results["mps_without_lock"] if r["concurrency"] == conc]
        counts = {
            "finished": sum(r["outcome"] == "finished" for r in rows),
            "crashed": sum(r["outcome"].startswith("exit status") for r in rows),
            "hung": sum(r["outcome"].startswith("no result") for r in rows),
        }
        text = ", ".join(f"{n} of {len(rows)} {what}" for what, n in counts.items() if n)
        parts.append(f"concurrency {conc}: {text}")
    return "; ".join(parts)


def plot(results: dict, out: Path) -> Path:
    """Left: p50 latency (bar) and p95 (whisker) against MAX_IMAGE_SIDE. Right: throughput against
    concurrency at CONCURRENCY_SIDE. One series per device and mode."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = [("cpu", "eager"), ("cpu", "torchscript"), ("mps", "eager")]
    colors = {("cpu", "eager"): "#6b6b6b", ("cpu", "torchscript"): "#f47230"}
    colors[("mps", "eager")] = "#257de0"
    rows = [r for r in results["configs"] if "failed" not in r]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    present = [s for s in series if any((r["device"], r["mode"]) == s for r in rows)]
    width = 0.8 / len(present)
    for i, (device, mode) in enumerate(present):
        pts = [
            r for r in rows if (r["device"], r["mode"]) == (device, mode) and r["concurrency"] == 1
        ]
        xs = [SIDES.index(r["max_image_side"]) + (i - (len(present) - 1) / 2) * width for r in pts]
        p50 = [r["p50_ms"] for r in pts]
        p95 = [r["p95_ms"] for r in pts]
        label = f"{device.upper()}, {mode}"
        left.bar(xs, p50, width * 0.9, color=colors[(device, mode)], label=label)
        left.errorbar(
            xs,
            p50,
            yerr=[[0] * len(p50), [b - a for a, b in zip(p50, p95, strict=True)]],
            fmt="none",
            ecolor="#1f1f1f",
            linewidth=0.7,
            capsize=2,
        )
        conc = sorted(
            (
                r
                for r in rows
                if (r["device"], r["mode"]) == (device, mode)
                and r["max_image_side"] == CONCURRENCY_SIDE
            ),
            key=lambda r: r["concurrency"],
        )
        right.plot(
            [r["concurrency"] for r in conc],
            [r["throughput_per_s"] for r in conc],
            marker="o",
            color=colors[(device, mode)],
            label=label,
        )
    left.set_xticks(range(len(SIDES)), [str(s) for s in SIDES])
    left.set_xlabel("MAX_IMAGE_SIDE (px), concurrency 1")
    left.set_ylabel("ms per call (bar p50, whisker p95)")
    right.set_xticks(CONCURRENCY)
    right.set_xlabel(f"concurrent calls (MAX_IMAGE_SIDE {CONCURRENCY_SIDE})")
    right.set_ylabel("throughput (calls per second)")
    right.set_ylim(bottom=0)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6")
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8)
    for r in results["configs"]:
        if "failed" in r and r["max_image_side"] == CONCURRENCY_SIDE and r["concurrency"] > 1:
            color = colors[(r["device"], r["mode"])]
            right.plot(r["concurrency"], 0, marker="x", color=color, markersize=8, clip_on=False)
            right.annotate(
                "process crashed",
                (r["concurrency"], 0),
                textcoords="offset points",
                xytext=(-4, 8),
                ha="right",
                fontsize=7,
                color=color,
            )
    if results.get("mps_without_lock"):
        fig.text(
            0.01,
            0.01,
            "MPS with the service's one-at-a-time forward lock removed: "
            + unlocked_summary(results),
            fontsize=7.5,
            color=colors[("mps", "eager")],
        )
    load = results["load_average_before"][0], results["load_average_after"][0]
    fig.suptitle(
        f"deeplabv3_resnet50, random weights, app.model.predict; torch {results['torch']}, "
        f"{results['machine']}; 1-min load average {load[0]} before, {load[1]} after",
        fontsize=9,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    main()
