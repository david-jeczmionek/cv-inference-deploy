"""Helpers of scripts/benchmark.py (no model needed)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("benchmark", ROOT / "scripts" / "benchmark.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


@pytest.mark.parametrize("q", [0.0, 0.5, 0.95, 1.0])
def test_percentile_matches_numpy_linear(q):
    np = pytest.importorskip("numpy")
    values = [5.0, 1.0, 9.5, 3.25, 7.0, 2.0, 8.0]
    assert benchmark._percentile(values, q) == pytest.approx(float(np.percentile(values, q * 100)))


def test_modes_take_turns_at_every_setting():
    configs = benchmark.configurations(mps=True)
    assert configs[:3] == [("cpu", False, 256, 1), ("cpu", True, 256, 1), ("mps", False, 256, 1)]
    assert len(configs) == 3 * (len(benchmark.SIDES) + len(benchmark.CONCURRENCY) - 1)
    assert len(set(configs)) == len(configs)
    assert all(d == "cpu" for d, *_ in benchmark.configurations(mps=False))


def test_unlocked_summary_counts_outcomes():
    rows = [
        {"concurrency": 2, "outcome": "finished"},
        {"concurrency": 2, "outcome": "no result after 180 s (killed)"},
        {"concurrency": 4, "outcome": "exit status -11"},
        {"concurrency": 4, "outcome": "exit status -11"},
    ]
    assert benchmark.unlocked_summary({"mps_without_lock": rows}) == (
        "concurrency 2: 1 of 2 finished, 1 of 2 hung; concurrency 4: 2 of 2 crashed"
    )
    assert benchmark.unlocked_summary({}) == ""


def test_a_hung_worker_is_killed_and_reported(monkeypatch):
    import subprocess

    def hang(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(benchmark.subprocess, "run", hang)
    assert benchmark._run(["--worker", "mps", "2"], {}, 5) == {
        "failed": "no result after 5 s (killed)"
    }
