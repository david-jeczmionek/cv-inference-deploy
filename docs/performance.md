# Performance

What one service process costs per request, as a function of `MAX_IMAGE_SIDE`, concurrency and
device. Measured with `make benchmark` ([`scripts/benchmark.py`](../scripts/benchmark.py)); every
number below is in [`results/latency.json`](../results/latency.json) unless another file is
named.

![p50 and p95 latency per image side, and throughput per concurrency, for CPU eager, CPU TorchScript and MPS](images/latency.png)

## Setup

- **What is timed**: `app.model.predict`, the per-request model path of the service
  (preprocessing, forward pass, class histogram; no HTTP and no mask PNG), on a 1600 x 1200 input,
  so every side limit downscales it.
- **Model**: `deeplabv3_resnet50` with random weights loaded through `WEIGHTS_PATH`, so nothing
  is downloaded. Speed does not depend on the weight values.
- **Runs**: each configuration runs in a fresh process, so its peak RSS is that of one service
  process. Each thread makes 2 untimed warm-up calls, then 10 timed ones. The modes take turns at
  each setting, so a change in load during the run hits them alike.
- **Machine and versions**: Apple M3 Pro (11 cores), macOS, torch 2.14.1, torchvision 0.29.1,
  Python 3.11.8, 5 torch threads (torch's default here). This is the torch already installed on
  the machine, not the 2.15.0 pinned in `requirements.txt`. The run was outside Docker: Docker on
  macOS runs a Linux VM with no MPS.
- **Load**: other jobs shared the machine. The 1-minute load average was 7.94 before the run and
  6.47 after.

## Results

Concurrency 1. Each cell gives p50 latency, p95 in brackets, then peak RSS.

| `MAX_IMAGE_SIDE` | Inference size | CPU, eager | CPU, TorchScript | MPS, eager |
|---|---|---|---|---|
| 256 | 256 x 192 | 176 ms (226), 836 MB | 191 ms (203), 901 MB | 39 ms (42), 689 MB |
| 512 | 512 x 384 | 880 ms (1056), 1111 MB | 706 ms (915), 1125 MB | 151 ms (158), 714 MB |
| 768 | 768 x 576 | 1586 ms (1624), 1727 MB | 1488 ms (1594), 1657 MB | 308 ms (331), 735 MB |
| 1024 (default) | 1024 x 768 | 2561 ms (2871), 2432 MB | 2726 ms (2932), 2334 MB | 734 ms (803), 736 MB |

`MAX_IMAGE_SIDE` 512, with that many threads calling `predict` and
`MAX_CONCURRENT_INFERENCES` set to match. Each cell gives throughput, then p50 latency, then peak
RSS.

| Concurrent calls | CPU, eager | CPU, TorchScript | MPS, eager (one forward pass at a time) |
|---|---|---|---|
| 1 | 1.14/s, 880 ms, 1111 MB | 1.34/s, 706 ms, 1125 MB | 6.70/s, 151 ms, 714 MB |
| 2 | 1.76/s, 1118 ms, 1563 MB | 1.76/s, 1094 ms, 1621 MB | 4.18/s, 498 ms, 756 MB |
| 4 | 1.93/s, 1973 ms, 2283 MB | 1.89/s, 2052 ms, 2298 MB | 5.80/s, 665 ms, 752 MB |

The MPS column falls from 6.70/s to 4.18/s between 1 and 2 concurrent calls in this run but not
in the earlier one; see "MPS throughput under concurrency" below.

## What the numbers say

- **`MAX_IMAGE_SIDE` sets latency and memory.** On the CPU, p50 rises from 176 ms at 256 px to
  2561 ms at the default 1024 px, and peak RSS from 836 MB to 2432 MB. Lowering the side limit
  is the first knob to turn, at some cost in mask detail.
- **MPS is several times faster than the CPU**: 151 ms against 880 ms at 512 px, 734 ms against
  2561 ms at 1024 px. Its RSS stays between 689 and 756 MB, but RSS does not count Metal's own
  allocations, so it is not the memory the model takes on the GPU.
- **On the CPU, concurrency buys a little throughput at a large cost in latency and memory.**
  Four concurrent calls give 1.93 calls/s instead of 1.14, but each call takes 1973 ms instead of
  880 ms and the process peaks at 2283 MB instead of 1111 MB: every call already uses the 5 torch
  threads, so parallel calls compete for the same cores. The default
  `MAX_CONCURRENT_INFERENCES=1` keeps latency and memory lowest; raise it only for throughput,
  and size the instance's memory to the table above.
- **TorchScript gives no speedup here.** Alternating calls in one process on a 384 x 512 input
  (`torchscript_agreement`), the eager model's p50 was 621.5 ms and the scripted and frozen one's
  648.8 ms (eager over TorchScript: 0.96). The outputs agree: the largest logit difference was
  2.2e-5 and 99.9995% of pixels got the same class. The per-configuration rows above differ in
  both directions, which is run-to-run noise (next point). `TORCHSCRIPT=true` stays as an option
  for other CPUs and torch builds; measure it there with `make benchmark` before turning it on.
- **Two runs differ by up to 27% in p50 at concurrency 1, and more with concurrency on MPS.**
  [`results/latency_run1.json`](../results/latency_run1.json) is an earlier run of the same
  configurations (before the in-process TorchScript timing was added) at a higher load (1-minute
  load average 9.14 before, 10.99 after). CPU TorchScript at 256 px: 150 ms there, 191 ms here;
  CPU eager at 1024 px: 2948 ms there, 2561 ms here; MPS at concurrency 2: 279 ms and 7.14
  calls/s there, 498 ms and 4.18 calls/s here. Peak RSS agrees within 7%. Treat differences of
  that size between configurations as noise.
- **MPS throughput under concurrency is not repeatable, and the drop in this run is unexplained.**
  With the one-at-a-time lock, MPS at 512 px serves 6.70 calls/s at concurrency 1, 4.18/s at 2
  and 5.80/s at 4 in `latency.json`; in `latency_run1.json` the same settings give 6.67, 7.14 and
  7.07 calls/s. The 1-minute load averages recorded around this run were lower than around the
  earlier one (7.94 and 6.47 against 9.14 and 10.99), and the load during each configuration was
  not recorded, so the files do not explain it. Treat it as unexplained run-to-run variation:
  the earlier run has no such drop, so it is not a reliable effect of concurrency. Measure MPS
  under concurrency on your machine before relying on either figure.
- **Concurrent forward passes on MPS crash the process.** With the service's one-at-a-time lock
  removed (`mps_without_lock`, 3 attempts per setting), 2 and 4 concurrent calls never finished:
  in this run 2 of 3 attempts at concurrency 2 hung past 180 s and the other crashed with SIGSEGV;
  all 3 at concurrency 4 crashed. In `latency_run1.json`, 5 of 6 attempts crashed (SIGABRT or
  SIGSEGV) and 1 hung. The service therefore runs MPS forward passes one at a time whatever
  `MAX_CONCURRENT_INFERENCES` says (`SERIAL_DEVICES` in `app/model.py`), and with that lock
  concurrency 2 and 4 serve without errors.

## Not covered

- One machine and one torch build. A Linux x86 server, a CUDA GPU or the pinned torch 2.15.0 can
  behave differently, so run `make benchmark` on the target hardware.
- No HTTP: upload parsing, auth, the rate limiter and JSON encoding are not timed, and neither is
  the optional mask PNG.
- One input size (1600 x 1200). Uploads smaller than `MAX_IMAGE_SIDE` are not upscaled, so they
  cost less.
- Accuracy is not measured: with random weights, only speed and memory mean anything.
