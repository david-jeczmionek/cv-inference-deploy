"""API tests.

The predict tests inject a tiny fake model into the lazy singleton so no
pretrained weights are downloaded and everything runs on CPU in milliseconds.
The checkpoint test builds a small torchvision model with random weights
(no download). Tests that need torch skip cleanly when it is not installed,
unless REQUIRE_MODEL_STACK=1 (set by `make test` and CI), which makes a
broken torch install fail instead.
"""

import asyncio
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from limits import parse_many

from app import main as app_main
from app.config import env_bool, env_int, env_list, env_str
from app.main import app

client = TestClient(app)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    """Default every test to dev mode: no API key, auth switched off explicitly."""
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setenv("AUTH_DISABLED", "true")


@pytest.fixture(autouse=True)
def reset_rate_limits():
    """The limiter keeps counts in memory; start every test with a clean slate."""
    app_main.limiter.reset()


requires_model_stack = pytest.mark.skipif(
    not app_main.TORCH_AVAILABLE,
    reason="torch/torchvision not installed: model stack unavailable",
)


def test_model_stack_importable_when_required():
    if os.environ.get("REQUIRE_MODEL_STACK") == "1":
        assert app_main.TORCH_AVAILABLE, app_main.MODEL_IMPORT_ERROR


# ============================================================
# Configuration parsing
# ============================================================


def test_env_int_empty_means_default(monkeypatch):
    monkeypatch.setenv("SOME_INT", "")
    assert env_int("SOME_INT", 1024) == 1024
    monkeypatch.delenv("SOME_INT")
    assert env_int("SOME_INT", 1024) == 1024
    monkeypatch.setenv("SOME_INT", " 512 ")
    assert env_int("SOME_INT", 1024) == 512


@pytest.mark.parametrize("raw", ["abc", "1.5", "0", "-3"])
def test_env_int_rejects_bad_values(monkeypatch, raw):
    monkeypatch.setenv("SOME_INT", raw)
    with pytest.raises(ValueError, match="SOME_INT"):
        env_int("SOME_INT", 1024)


def test_env_str_and_env_bool(monkeypatch):
    monkeypatch.setenv("S", "  x ")
    assert env_str("S", "d") == "x"
    monkeypatch.setenv("S", "")
    assert env_str("S", "d") == "d"
    for raw, want in [
        ("1", True),
        ("TRUE", True),
        ("on", True),
        ("0", False),
        ("no", False),
        ("", False),
    ]:
        monkeypatch.setenv("B", raw)
        assert env_bool("B") is want
    monkeypatch.setenv("B", "treu")
    with pytest.raises(ValueError, match="B must be true or false"):
        env_bool("B")


def test_env_int_min_boundary(monkeypatch):
    monkeypatch.setenv("X", "1")
    assert env_int("X", 5, minimum=1) == 1


def test_env_list_strips_whitespace(monkeypatch):
    monkeypatch.setenv("SOME_LIST", "https://a.example.com, https://b.example.com ,")
    assert env_list("SOME_LIST") == ["https://a.example.com", "https://b.example.com"]
    monkeypatch.setenv("SOME_LIST", "")
    assert env_list("SOME_LIST") == []


@requires_model_stack
def test_copied_env_example_keeps_inference_enabled():
    """`MAX_IMAGE_SIDE=` (empty, as in a copied .env) must not disable the model
    stack, and a malformed value must stop the import instead of being
    reported as missing torch. Runs in a subprocess so the module state of
    this test session is untouched."""
    script = (
        "import importlib, os, sys\n"
        "from app import main\n"
        "assert main.TORCH_AVAILABLE, main.MODEL_IMPORT_ERROR\n"
        "assert main.model_module.MAX_SIDE == 1024\n"
        "os.environ['MAX_IMAGE_SIDE'] = 'abc'\n"
        "del sys.modules['app.model']; delattr(sys.modules['app'], 'model')\n"
        "try:\n"
        "    importlib.reload(main)\n"
        "except ValueError as e:\n"
        "    print('ValueError:', e)\n"
        "else:\n"
        "    sys.exit('malformed MAX_IMAGE_SIDE was swallowed')\n"
    )
    env = {**os.environ, "MAX_IMAGE_SIDE": "", "OMP_NUM_THREADS": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "MAX_IMAGE_SIDE must be an integer" in proc.stdout


@requires_model_stack
def test_class_names_from_env(monkeypatch):
    from app import model as model_module

    monkeypatch.delenv("CLASS_NAMES", raising=False)
    monkeypatch.delenv("NUM_CLASSES", raising=False)
    assert model_module._class_names() == model_module.VOC_CLASSES
    monkeypatch.setenv("NUM_CLASSES", "3")
    assert model_module._class_names() == ["0", "1", "2"]
    monkeypatch.setenv("CLASS_NAMES", "sky, road, car")
    assert model_module._class_names() == ["sky", "road", "car"]
    monkeypatch.setenv("NUM_CLASSES", "4")
    with pytest.raises(ValueError, match="CLASS_NAMES"):
        model_module._class_names()


# ============================================================
# Liveness / readiness
# ============================================================


def test_healthz_always_200():
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_readyz_503_before_model_loaded(monkeypatch):
    if app_main.TORCH_AVAILABLE:
        from app import model as model_module

        monkeypatch.setattr(model_module, "_model", None)
    resp = client.get("/readyz")
    assert resp.status_code == 503
    body = resp.json()
    assert body["ready"] is False
    assert body["model_loaded"] is False
    assert body["detail"]


def test_probes_do_not_wait_for_a_worker_thread(monkeypatch):
    # /predict runs in the worker threads and can hold one for INFERENCE_QUEUE_TIMEOUT_S while it
    # waits for an inference slot. The probes must answer even when every thread is taken, so they
    # must not need one: fail any use of the pool while they run.
    import fastapi.routing

    def no_threads(*args, **kwargs):
        raise AssertionError("a probe used the worker thread pool")

    monkeypatch.setattr(fastapi.routing, "run_in_threadpool", no_threads)
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code in (200, 503)
    assert client.get("/metrics").status_code == 200


# ============================================================
# Auth
# ============================================================


def test_model_info_401_when_api_key_set_and_header_missing(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    resp = client.get("/model/info")
    assert resp.status_code == 401


def test_model_info_401_when_api_key_wrong(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    resp = client.get("/model/info", headers={"X-API-Key": "wrong"})
    assert resp.status_code == 401


@requires_model_stack
def test_model_info_ok_with_correct_key(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    resp = client.get("/model/info", headers={"X-API-Key": "test-secret"})
    assert resp.status_code == 200
    assert resp.json()["num_classes"] == 21


@requires_model_stack
def test_model_info_ok_in_dev_mode_without_key():
    resp = client.get("/model/info")
    assert resp.status_code == 200


@pytest.mark.parametrize("disabled", [None, "", "false"])
def test_auth_fails_closed_without_a_key_unless_disabled(monkeypatch, disabled):
    if disabled is None:
        monkeypatch.delenv("AUTH_DISABLED")
    else:
        monkeypatch.setenv("AUTH_DISABLED", disabled)
    resp = client.get("/model/info")
    assert resp.status_code == 503 and "API_KEY" in resp.json()["detail"]
    resp = client.post("/predict", files={"file": ("t.png", _make_test_image(), "image/png")})
    assert resp.status_code == 503
    assert client.get("/healthz").status_code == 200  # probes stay unauthenticated


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
def test_make_run_switches_auth_off_only_for_local_development():
    out = subprocess.run(["make", "-n", "run"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert "AUTH_DISABLED=${AUTH_DISABLED:-true} uvicorn app.main:app" in out.stdout


def test_a_key_is_enforced_even_with_auth_disabled(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    assert client.get("/model/info").status_code == 401


def test_malformed_auth_disabled_stops_startup():
    env = {**os.environ, "AUTH_DISABLED": "maybe"}
    out = subprocess.run(
        [sys.executable, "-c", "import app.main"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert out.returncode != 0 and "AUTH_DISABLED must be true or false" in out.stderr


# ============================================================
# Predict (with an injected dummy model — no weight download)
# ============================================================


def _make_test_image(width=32, height=24) -> bytes:
    from PIL import Image

    img = Image.new("RGB", (width, height), color=(120, 180, 60))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _png_upload(width=32, height=24):
    return {"file": ("test.png", _make_test_image(width, height), "image/png")}


def _dummy_seg(num_classes: int):
    """Segmentation stand-in that labels every pixel as class 0."""
    import torch

    class DummySeg(torch.nn.Module):
        def forward(self, x):
            n, _, h, w = x.shape
            logits = torch.zeros(n, num_classes, h, w)
            logits[:, 0] = 1.0
            return {"out": logits}

    return DummySeg().eval()


@pytest.fixture
def dummy_model(monkeypatch):
    """Install a trivial segmentation model into the lazy singleton."""
    if not app_main.TORCH_AVAILABLE:
        pytest.skip("torch/torchvision not installed: model stack unavailable")
    import torch

    from app import model as model_module

    monkeypatch.setattr(model_module, "_model", _dummy_seg(len(model_module.CLASS_NAMES)))
    monkeypatch.setattr(model_module, "_device", torch.device("cpu"))
    monkeypatch.setattr(model_module, "_model_name", "dummy_seg")
    return model_module


def test_predict_returns_histogram(dummy_model):
    resp = client.post("/predict", files=_png_upload())
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_name"] == "dummy_seg"
    assert body["width"] == 32 and body["height"] == 24
    assert body["class_histogram"] == {"background": 1.0}
    assert body["mask_png_base64"] is None
    assert body["inference_ms"] >= 0


def test_predict_with_mask(dummy_model):
    import base64

    import numpy as np
    from PIL import Image

    resp = client.post(
        "/predict?include_mask=true",
        files={"file": ("test.png", _make_test_image(), "image/png")},
    )
    assert resp.status_code == 200
    mask = Image.open(io.BytesIO(base64.b64decode(resp.json()["mask_png_base64"])))
    assert mask.format == "PNG" and mask.mode == "P"
    assert mask.size == (32, 24)
    assert np.all(np.asarray(mask) == 0)  # class index 0 = background


def test_predict_downscales_to_max_side(dummy_model):
    resp = client.post(
        "/predict",
        files={"file": ("big.png", _make_test_image(2 * dummy_model.MAX_SIDE, 300), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["width"] == dummy_model.MAX_SIDE and body["height"] == 150


def test_predict_rejects_non_image(dummy_model):
    resp = client.post(
        "/predict",
        files={"file": ("junk.bin", b"not an image at all", "application/octet-stream")},
    )
    assert resp.status_code == 400


def test_predict_401_when_api_key_set(monkeypatch, dummy_model):
    monkeypatch.setenv("API_KEY", "test-secret")
    resp = client.post(
        "/predict",
        files={"file": ("test.png", _make_test_image(), "image/png")},
    )
    assert resp.status_code == 401


def test_readyz_200_after_model_loaded(dummy_model):
    resp = client.get("/readyz")
    assert resp.status_code == 200
    assert resp.json() == {"ready": True, "model_loaded": True, "detail": None}


def test_predict_rate_limited(dummy_model):
    allowed = parse_many(app_main.PREDICT_RATE_LIMIT)[0].amount
    codes = [client.post("/predict", files=_png_upload()).status_code for _ in range(allowed + 1)]
    assert codes == [200] * allowed + [429]


def test_predict_413_above_pixel_cap(monkeypatch, dummy_model):
    monkeypatch.setattr(app_main, "MAX_IMAGE_PIXELS", 32 * 24 - 1)
    resp = client.post("/predict", files=_png_upload(32, 24))
    assert resp.status_code == 413


def test_predict_500_hides_exception_text(monkeypatch, dummy_model):
    def broken_predict(*args, **kwargs):
        raise RuntimeError("secret /srv/path/weights.pth")

    monkeypatch.setattr(dummy_model, "run", broken_predict)
    resp = client.post("/predict", files=_png_upload())
    assert resp.status_code == 500
    assert "/srv/path" not in resp.json()["detail"]


def test_endpoints_503_without_model_stack(monkeypatch):
    monkeypatch.setattr(app_main, "TORCH_AVAILABLE", False)
    monkeypatch.setattr(app_main, "MODEL_IMPORT_ERROR", "ImportError: No module named 'torch'")
    resp = client.get("/readyz")
    assert resp.status_code == 503
    assert "failed to import" in resp.json()["detail"]
    assert "No module named" not in resp.json()["detail"]
    assert client.get("/model/info").status_code == 503
    resp = client.post("/predict", files=_png_upload())
    assert resp.status_code == 503
    assert "No module named" not in resp.json()["detail"]


# ============================================================
# CORS
# ============================================================


def test_cors_preflight_allowed_origin():
    origin = app_main.ALLOWED_ORIGINS[0]
    resp = client.options(
        "/predict", headers={"Origin": origin, "Access-Control-Request-Method": "POST"}
    )
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == origin


def test_cors_preflight_disallowed_origin():
    resp = client.options(
        "/predict",
        headers={
            "Origin": "https://not-allowed.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert resp.status_code == 400
    assert "access-control-allow-origin" not in resp.headers


# ============================================================
# Model loading: lazy, warm start, custom checkpoints
# ============================================================


@pytest.fixture
def fresh_model_state(monkeypatch):
    """Empty lazy singleton on CPU; everything is restored after the test."""
    if not app_main.TORCH_AVAILABLE:
        pytest.skip("torch/torchvision not installed: model stack unavailable")
    import torch

    from app import model as model_module

    for name, value in [
        ("_model", None),
        ("_device", None),
        ("_model_name", None),
        ("_warm_thread", None),
        ("_warm_failed", False),
        ("_load_error", None),
    ]:
        monkeypatch.setattr(model_module, name, value)
    monkeypatch.setattr(model_module, "select_device", lambda: torch.device("cpu"))
    return model_module


def _register_factory(monkeypatch, model_module, name, factory):
    monkeypatch.setattr(model_module.segmentation_models, name, factory, raising=False)
    monkeypatch.setenv("MODEL_NAME", name)
    monkeypatch.delenv("WEIGHTS_PATH", raising=False)


def test_inference_ms_excludes_lazy_load(monkeypatch, fresh_model_state):
    import time

    def slow_factory(**kwargs):
        time.sleep(0.5)
        return _dummy_seg(len(fresh_model_state.CLASS_NAMES))

    _register_factory(monkeypatch, fresh_model_state, "slow_dummy", slow_factory)
    resp = client.post("/predict", files=_png_upload())
    assert resp.status_code == 200
    assert resp.json()["inference_ms"] < 500


def test_warm_start_loads_in_background(monkeypatch, fresh_model_state):
    import threading

    release = threading.Event()

    def blocking_factory(**kwargs):
        release.wait(timeout=10)
        return _dummy_seg(len(fresh_model_state.CLASS_NAMES))

    _register_factory(monkeypatch, fresh_model_state, "blocking_dummy", blocking_factory)
    monkeypatch.setenv("WARM_START", "true")
    with TestClient(app) as warm_client:  # runs the lifespan
        # The lifespan has returned while the load is still running.
        assert warm_client.get("/healthz").status_code == 200
        resp = warm_client.get("/readyz")
        assert resp.status_code == 503
        assert "background" in resp.json()["detail"]
        release.set()
        fresh_model_state._warm_thread.join(timeout=10)
        assert warm_client.get("/readyz").status_code == 200


def test_warm_start_failure_reported_by_readyz(monkeypatch, fresh_model_state):
    def failing_factory(**kwargs):
        raise RuntimeError("download failed")

    _register_factory(monkeypatch, fresh_model_state, "failing_dummy", failing_factory)
    monkeypatch.setenv("WARM_START", "true")
    with TestClient(app) as warm_client:
        fresh_model_state._warm_thread.join(timeout=10)
        resp = warm_client.get("/readyz")
    assert resp.status_code == 503
    assert "warm start failed" in resp.json()["detail"]


@pytest.mark.parametrize("wrap", [False, True])
def test_finetuned_checkpoint_with_aux_head_and_custom_classes(
    tmp_path, monkeypatch, fresh_model_state, wrap
):
    """A fine-tune started from torchvision's pretrained weights carries
    aux_classifier.* tensors and usually has its own class count."""
    import torch
    from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

    torch.manual_seed(0)
    src = deeplabv3_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=3, aux_loss=True
    )
    state = src.state_dict()
    path = tmp_path / "finetuned.pth"
    # wrap=True mimics torchvision's reference train.py checkpoint layout
    torch.save({"model": state, "epoch": 5} if wrap else state, path)

    monkeypatch.setenv("MODEL_NAME", "deeplabv3_mobilenet_v3_large")
    monkeypatch.setenv("WEIGHTS_PATH", str(path))
    monkeypatch.setattr(fresh_model_state, "CLASS_NAMES", ["sky", "road", "car"])

    model = fresh_model_state.get_model()
    assert model.aux_classifier is None
    assert torch.equal(model.classifier[4].weight, state["classifier.4.weight"])

    resp = client.post("/predict", files=_png_upload(64, 48))
    assert resp.status_code == 200, resp.text
    assert set(resp.json()["class_histogram"]) <= {"sky", "road", "car"}
    info = client.get("/model/info").json()
    assert info["num_classes"] == 3 and info["classes"] == ["sky", "road", "car"]


@pytest.mark.parametrize("serial", [True, False])
def test_forward_passes_run_one_at_a_time_on_serial_devices(monkeypatch, dummy_model, serial):
    """MPS is in SERIAL_DEVICES; here the CPU stands in for it, so the test runs anywhere."""
    import threading
    import time

    import torch

    active, most = [0], [0]
    lock = threading.Lock()

    class SlowSeg(torch.nn.Module):
        def forward(self, x):
            with lock:
                active[0] += 1
                most[0] = max(most[0], active[0])
            time.sleep(0.05)
            with lock:
                active[0] -= 1
            return {"out": torch.zeros(x.shape[0], 2, *x.shape[2:])}

    assert "mps" in dummy_model.SERIAL_DEVICES
    monkeypatch.setattr(dummy_model, "_model", SlowSeg())
    monkeypatch.setattr(dummy_model, "_inference_slots", threading.BoundedSemaphore(4))
    monkeypatch.setattr(dummy_model, "SERIAL_DEVICES", frozenset({"cpu"} if serial else ()))
    from PIL import Image

    image = Image.new("RGB", (32, 24))
    threads = [threading.Thread(target=dummy_model.predict, args=(image,)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert (most[0] == 1) is serial


@requires_model_stack
def test_torchscript_model_matches_eager_at_two_input_sizes():
    import torch
    from torchvision.models.segmentation import deeplabv3_resnet50

    from app import model as model_module

    torch.manual_seed(0)
    eager = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=21).eval()
    compiled = model_module.to_torchscript(eager)
    assert isinstance(compiled, torch.jit.ScriptModule)
    for shape in [(1, 3, 96, 128), (1, 3, 75, 113)]:  # scripting keeps the size dynamic
        x = torch.randn(shape)
        with torch.inference_mode():
            a, b = eager(x)["out"], compiled(x)["out"]
        assert a.shape == b.shape and torch.allclose(a, b, atol=1e-4, rtol=1e-4)
        assert (a.argmax(1) == b.argmax(1)).float().mean() > 0.999


def test_random_weights_script_serves_with_and_without_torchscript(
    tmp_path, monkeypatch, fresh_model_state
):
    import torch

    path = tmp_path / "random.pth"
    env = {**os.environ, "MODEL_NAME": "deeplabv3_mobilenet_v3_large"}
    env.pop("WEIGHTS_PATH", None)
    out = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "random_weights.py"), str(path)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    monkeypatch.setenv("MODEL_NAME", "deeplabv3_mobilenet_v3_large")
    monkeypatch.setenv("WEIGHTS_PATH", str(path))
    upload = _png_upload(64, 48)
    histograms = {}
    for torchscript in (False, True):
        monkeypatch.setattr(fresh_model_state, "TORCHSCRIPT", torchscript)
        monkeypatch.setattr(fresh_model_state, "_model", None)
        model = fresh_model_state.get_model()
        assert isinstance(model, torch.jit.ScriptModule) == torchscript
        resp = client.post("/predict", files=upload)
        assert resp.status_code == 200, resp.text
        histograms[torchscript] = resp.json()["class_histogram"]
    assert histograms[True] == pytest.approx(histograms[False], abs=1e-3)


def test_pretrained_path_rejects_non_voc_class_count(monkeypatch, fresh_model_state):
    monkeypatch.delenv("WEIGHTS_PATH", raising=False)
    monkeypatch.setattr(fresh_model_state, "CLASS_NAMES", ["a", "b"])
    with pytest.raises(ValueError, match="WEIGHTS_PATH"):
        fresh_model_state.get_model()


# ============================================================
# Checkpoint loading
# ============================================================


@requires_model_stack
@pytest.mark.parametrize("suffix, wrap", [(".ckpt", True), (".pth", False), (".pth", True)])
def test_load_weights_formats(tmp_path, suffix, wrap):
    import torch

    from app import model as model_module

    torch.manual_seed(0)
    src = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.Conv2d(4, 2, 1))
    state = src.state_dict()
    if suffix == ".ckpt":  # Lightning: nested and prefixed with the module attribute
        state = {"state_dict": {f"model.{k}": v for k, v in state.items()}, "epoch": 3}
    elif wrap:
        state = {"state_dict": state}
    path = tmp_path / f"weights{suffix}"
    torch.save(state, path)

    dst = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.Conv2d(4, 2, 1))
    model_module.load_weights(dst, str(path), torch.device("cpu"))
    for a, b in zip(src.state_dict().values(), dst.state_dict().values(), strict=True):
        assert torch.equal(a, b)


@requires_model_stack
def test_load_weights_rejects_unknown_suffix(tmp_path):
    import torch

    from app import model as model_module

    path = tmp_path / "weights.bin"
    torch.save({}, path)
    with pytest.raises(ValueError):
        model_module.load_weights(torch.nn.Linear(1, 1), str(path), torch.device("cpu"))


# ============================================================
# Defaults, boundaries and preprocessing
# ============================================================


def test_documented_defaults():
    # The settings are read at import, so read them in a fresh interpreter without them set.
    names = ("PREDICT_RATE_LIMIT", "INFO_RATE_LIMIT", "MAX_IMAGE_PIXELS", "MAX_IMAGE_SIDE")
    env = {k: v for k, v in os.environ.items() if k not in names}
    script = (
        "import json\n"
        "from app import main\n"
        "side = main.model_module.MAX_SIDE if main.TORCH_AVAILABLE else None\n"
        "print(json.dumps([main.PREDICT_RATE_LIMIT, main.INFO_RATE_LIMIT,"
        " main.MAX_IMAGE_PIXELS, side]))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env={**env, "OMP_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    rate, info_rate, pixels, side = json.loads(proc.stdout.strip().splitlines()[-1])
    assert (rate, info_rate, pixels) == ("10/minute", "60/minute", 50_000_000)
    assert side == (1024 if app_main.TORCH_AVAILABLE else None)


def test_predict_accepts_image_at_pixel_cap(monkeypatch, dummy_model):
    monkeypatch.setattr(app_main, "MAX_IMAGE_PIXELS", 32 * 24)
    assert client.post("/predict", files=_png_upload(32, 24)).status_code == 200


def test_predict_keeps_image_exactly_max_side_wide(dummy_model):
    side = dummy_model.MAX_SIDE
    resp = client.post("/predict", files=_png_upload(side, 10))
    assert resp.json()["width"] == side


def test_predict_decompression_bomb_is_413(monkeypatch, dummy_model):
    from PIL import Image

    def bomb(*args, **kwargs):
        raise Image.DecompressionBombError("too big")

    monkeypatch.setattr(app_main.Image, "open", bomb)
    assert client.post("/predict", files=_png_upload()).status_code == 413


def test_predict_rejects_16_bit_images(dummy_model):
    import numpy as np
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.arange(64, dtype=np.uint16).reshape(8, 8) * 1000).save(buf, "PNG")
    resp = client.post("/predict", files={"file": ("g.png", buf.getvalue(), "image/png")})
    assert resp.status_code == 415


def test_predict_applies_exif_orientation(dummy_model):
    import base64

    from PIL import Image

    img = Image.new("RGB", (40, 20), (10, 20, 30))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees when displayed: 20 x 40
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    resp = client.post(
        "/predict?include_mask=true", files={"file": ("p.jpg", buf.getvalue(), "image/jpeg")}
    )
    body = resp.json()
    assert (body["width"], body["height"]) == (20, 40)
    mask = Image.open(io.BytesIO(base64.b64decode(body["mask_png_base64"])))
    assert mask.size == (20, 40)


@requires_model_stack
def test_preprocess_matches_hand_computed_normalisation():
    import torch
    from PIL import Image

    from app import model as model_module

    tensor, size = model_module._preprocess(Image.new("RGB", (4, 4), (255, 0, 128)))
    assert size == (4, 4) and tensor.shape == (1, 3, 4, 4)
    mean = torch.tensor(model_module._IMAGENET_MEAN)
    std = torch.tensor(model_module._IMAGENET_STD)
    want = (torch.tensor([255.0, 0.0, 128.0]) / 255.0 - mean) / std
    assert torch.allclose(tensor[0, :, 0, 0], want, atol=1e-6)
    for mode in ("RGBA", "L"):
        assert model_module._preprocess(Image.new(mode, (5, 3)))[0].shape == (1, 3, 3, 5)


@requires_model_stack
@pytest.mark.parametrize("size", [(780, 520), (2048, 1040)])
def test_preprocess_matches_torchvision_transform(size):
    # torchvision resizes the shorter side to 520; this app caps the longer side at
    # MAX_IMAGE_SIDE (1024). The two agree where both give the same size: 780 x 520 is kept by
    # both (conversion and normalisation only), and 2048 x 1040 becomes 1024 x 520 in both, so
    # the resize itself is compared too.
    import numpy as np
    import torch
    from PIL import Image
    from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights

    from app import model as model_module

    assert model_module.MAX_SIDE == 1024
    rng = np.random.default_rng(0)
    w, h = size
    img = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
    ref = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1.transforms()(img).unsqueeze(0)
    tensor, out_size = model_module._preprocess(img)
    assert out_size == (min(w, 1024), 520) and tensor.shape == ref.shape
    assert torch.allclose(tensor, ref, atol=1e-5)


def test_predict_maps_classes_by_pixel_content(monkeypatch, dummy_model):
    """Left half person (15), right half dog (12), chosen from the input."""
    import torch

    class HalfModel(torch.nn.Module):
        def forward(self, x):
            n, _, h, w = x.shape
            logits = torch.zeros(n, 21, h, w)
            logits[:, 0] = 1.0
            logits[:, 15, :, : w // 2] = 2.0
            logits[:, 12, :, w // 2 :] = 2.0
            return {"out": logits}

    monkeypatch.setattr(dummy_model, "_model", HalfModel().eval())
    body = client.post("/predict?include_mask=true", files=_png_upload(32, 24)).json()
    assert body["class_histogram"] == {"dog": 0.5, "person": 0.5}
    import base64

    import numpy as np
    from PIL import Image

    mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["mask_png_base64"]))))
    assert set(np.unique(mask[:, :16])) == {15} and set(np.unique(mask[:, 16:])) == {12}


def test_inference_ms_is_measured_in_milliseconds(monkeypatch, dummy_model):
    import types

    ticks = iter([0.0, 0.25])
    # Replace only app.model's `time` name, so other libraries keep the real clock.
    monkeypatch.setattr(
        dummy_model, "time", types.SimpleNamespace(perf_counter=lambda: next(ticks))
    )
    assert client.post("/predict", files=_png_upload()).json()["inference_ms"] == 250.0


def test_inference_ms_excludes_the_wait_for_a_slot(monkeypatch, dummy_model):
    import threading

    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(dummy_model, "_inference_slots", slots)
    slots.acquire()  # another request holds the only slot for 0.5 s
    threading.Timer(0.5, slots.release).start()
    resp = client.post("/predict", files=_png_upload())
    assert resp.status_code == 200
    assert resp.json()["inference_ms"] < 400


@requires_model_stack
def test_palette_keeps_background_black_and_classes_distinct():
    from app import model as model_module

    pal = model_module._voc_palette()
    assert pal[:3] == [0, 0, 0]
    colours = {tuple(pal[i * 3 : i * 3 + 3]) for i in range(21)}
    assert len(colours) == 21
    assert tuple(pal[8 * 3 : 8 * 3 + 3]) == (64, 0, 0)  # VOC "cat"


def test_class_with_index_beyond_names_gets_numeric_label(monkeypatch, dummy_model):
    import torch

    class TwoClasses(torch.nn.Module):
        """Left half class 0, right half class 1, which has no name."""

        def forward(self, x):
            n, _, h, w = x.shape
            logits = torch.zeros(n, 2, h, w)
            logits[:, 0, :, : w // 2] = 1.0
            logits[:, 1, :, w // 2 :] = 1.0
            return {"out": logits}

    monkeypatch.setattr(dummy_model, "CLASS_NAMES", ["only"])
    monkeypatch.setattr(dummy_model, "_model", TwoClasses().eval())
    histogram = client.post("/predict", files=_png_upload(32, 24)).json()["class_histogram"]
    assert histogram == {"only": 0.5, "1": 0.5}


@requires_model_stack
def test_class_names_reject_duplicates_and_too_many(monkeypatch):
    from app import model as model_module

    monkeypatch.setenv("CLASS_NAMES", "bg,road,road")
    monkeypatch.delenv("NUM_CLASSES", raising=False)
    with pytest.raises(ValueError, match="duplicate"):
        model_module._class_names()
    monkeypatch.delenv("CLASS_NAMES")
    monkeypatch.setenv("NUM_CLASSES", "257")
    with pytest.raises(ValueError, match="256"):
        model_module._class_names()


# ============================================================
# Model name, weights path, failures, concurrency
# ============================================================


@requires_model_stack
@pytest.mark.parametrize("name", ["typo", "DeepLabV3", "deeplabv3", "_deeplabv3_resnet"])
def test_bad_model_name_is_rejected(name):
    from app import model as model_module

    with pytest.raises(ValueError, match="Unknown torchvision"):
        model_module._resolve_factory(name)


def test_empty_model_name_means_default(monkeypatch, fresh_model_state):
    monkeypatch.setenv("MODEL_NAME", "")
    assert fresh_model_state.model_name() == "deeplabv3_resnet50"
    assert client.get("/model/info").json()["model_name"] == "deeplabv3_resnet50"


@requires_model_stack
def test_missing_weights_path_and_bad_warm_start_stop_startup():
    script = (
        "import sys\n"
        "try:\n"
        "    from app import model\n"
        "except {exc} as e:\n"
        "    print('refused:', e)\n"
        "else:\n"
        "    sys.exit('startup was not stopped')\n"
    )
    cases = [
        ({"MODEL_NAME": "typo"}, "ValueError", "Unknown torchvision"),
        ({"WEIGHTS_PATH": "/nope.pth"}, "FileNotFoundError", "WEIGHTS_PATH"),
        ({"WARM_START": "maybe"}, "ValueError", "WARM_START"),
    ]
    for env, exc, text in cases:
        proc = subprocess.run(
            [sys.executable, "-c", script.format(exc=exc)],
            cwd=REPO_ROOT,
            env={**os.environ, "OMP_NUM_THREADS": "1", **env},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        assert text in proc.stdout


def test_lazy_load_failure_is_503_and_reported_by_readyz(monkeypatch, fresh_model_state):
    def failing_factory(**kwargs):
        raise RuntimeError("weights missing at /srv/secret")

    _register_factory(monkeypatch, fresh_model_state, "failing_lazy", failing_factory)
    resp = client.post("/predict", files=_png_upload())
    assert resp.status_code == 503
    assert "/srv/secret" not in resp.json()["detail"]
    ready = client.get("/readyz")
    assert ready.status_code == 503 and "load failed" in ready.json()["detail"]


@requires_model_stack
def test_pt_checkpoint_is_accepted(tmp_path):
    import torch

    from app import model as model_module

    net = torch.nn.Conv2d(3, 2, 1)
    path = tmp_path / "w.pt"
    torch.save(net.state_dict(), path)
    other = torch.nn.Conv2d(3, 2, 1)
    model_module.load_weights(other, str(path), torch.device("cpu"))
    assert torch.equal(net.weight, other.weight)


def test_pretrained_path_drops_aux_head(monkeypatch, fresh_model_state):
    from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

    def factory(weights=None, **kwargs):
        assert weights == "DEFAULT"
        return deeplabv3_mobilenet_v3_large(
            weights=None, weights_backbone=None, num_classes=21, aux_loss=True
        )

    _register_factory(monkeypatch, fresh_model_state, "aux_dummy", factory)
    assert fresh_model_state.get_model().aux_classifier is None


def test_busy_inference_slots_return_503_with_retry_after(monkeypatch, dummy_model):
    import threading

    monkeypatch.setattr(dummy_model, "_inference_slots", threading.BoundedSemaphore(1))
    monkeypatch.setattr(dummy_model, "INFERENCE_QUEUE_TIMEOUT_S", 0.05)
    dummy_model._inference_slots.acquire()
    resp = client.post("/predict", files=_png_upload())
    assert resp.status_code == 503
    assert resp.headers["retry-after"]


def test_concurrent_large_uploads_hold_at_most_one_decoded_image_per_slot(monkeypatch, dummy_model):
    """Eight 2000x2000 uploads at once with two slots: requests wait for a slot with the image
    header only, so no more than two uploads are ever decoded at the same time."""
    import threading
    import time

    from PIL import ImageFile

    monkeypatch.setattr(dummy_model, "_inference_slots", threading.BoundedSemaphore(2))
    lock, decoded, most = threading.Lock(), set(), [0]
    load, close = ImageFile.ImageFile.load, ImageFile.ImageFile.close

    def counting_load(self):
        if self.size == (2000, 2000) and id(self) not in decoded:
            with lock:
                decoded.add(id(self))
                most[0] = max(most[0], len(decoded))
            time.sleep(0.05)  # keep the decoded image alive long enough to overlap
        return load(self)

    def counting_close(self):
        with lock:
            decoded.discard(id(self))
        return close(self)

    monkeypatch.setattr(ImageFile.ImageFile, "load", counting_load)  # PNG uploads decode here
    monkeypatch.setattr(ImageFile.ImageFile, "close", counting_close)
    upload = _png_upload(2000, 2000)
    codes = []

    def post():
        codes.append(client.post("/predict", files=upload).status_code)

    threads = [threading.Thread(target=post) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert codes == [200] * 8
    assert most[0] == 2  # two at a time: bounded by the slots, and the slots are used
    assert not decoded  # every decoded upload was freed


def test_openapi_lists_every_error_status_the_routes_return():
    paths = app.openapi()["paths"]
    predict = set(paths["/predict"]["post"]["responses"])
    assert {"400", "401", "411", "413", "415", "422", "429", "500", "503"} <= predict
    assert {"401", "429", "503"} <= set(paths["/model/info"]["get"]["responses"])


def test_cors_allows_only_get_and_post():
    resp = client.options(
        "/predict",
        headers={"Origin": app_main.ALLOWED_ORIGINS[0], "Access-Control-Request-Method": "POST"},
    )
    assert resp.headers["access-control-allow-methods"] == "GET, POST"


# ============================================================
# Calling the app as an ASGI server would
# ============================================================


def _multipart(payload: bytes) -> tuple[bytes, str]:
    """A one-file multipart/form-data body and its Content-Type."""
    body = (
        b'--x\r\nContent-Disposition: form-data; name="file"; filename="t.png"\r\n'
        b"Content-Type: image/png\r\n\r\n" + payload + b"\r\n--x--\r\n"
    )
    return body, "multipart/form-data; boundary=x"


def _asgi_request(
    body: bytes,
    headers=(),
    path="/predict",
    root_path="",
    client="203.0.113.7",
    method="POST",
    content_length=True,
):
    """Call the app as uvicorn would, handing it the body in 64 KiB chunks. As with
    `uvicorn --root-path`, scope["path"] starts with root_path. Header values may be str or
    raw bytes.

    Returns (status, response headers, response body, body chunks the app received).
    """
    chunks = [body[i : i + 65536] for i in range(0, len(body), 65536)]
    received = 0
    messages = []

    async def receive():
        nonlocal received
        if received < len(chunks):
            received += 1
            return {
                "type": "http.request",
                "body": chunks[received - 1],
                "more_body": received < len(chunks),
            }
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)

    raw_headers = [(b"content-length", str(len(body)).encode())] if content_length else []
    raw_headers += [
        (k.lower().encode(), v if isinstance(v, bytes) else v.encode()) for k, v in headers
    ]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": root_path + path,
        "raw_path": (root_path + path).encode(),
        "root_path": root_path,
        "query_string": b"",
        "headers": raw_headers,
        "client": (client, 50000),
        "server": ("testserver", 80),
    }
    asyncio.run(app(scope, receive, send))
    start = next(m for m in messages if m["type"] == "http.response.start")
    body_out = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return start["status"], dict(start["headers"]), body_out, received


# ============================================================
# Upload size, checked before the body is read
# ============================================================


def test_upload_over_the_limit_is_refused_before_the_form_is_parsed(monkeypatch, dummy_model):
    from starlette.requests import Request as StarletteRequest

    def no_parsing(*args, **kwargs):
        raise AssertionError("the multipart body was parsed")

    monkeypatch.setattr(app_main, "MAX_UPLOAD_BYTES", 1000)
    monkeypatch.setattr(StarletteRequest, "form", no_parsing)
    resp = client.post("/predict", files={"file": ("t.png", b"x" * 2000, "image/png")})
    assert resp.status_code == 413 and "MAX_UPLOAD_BYTES=1000" in resp.json()["detail"]


def test_upload_under_the_limit_is_served(monkeypatch, dummy_model):
    monkeypatch.setattr(app_main, "MAX_UPLOAD_BYTES", 1_000_000)
    assert client.post("/predict", files=_png_upload()).status_code == 200


def test_upload_without_content_length_is_refused(dummy_model):
    def chunks():
        yield b"--x\r\n"

    resp = client.post(
        "/predict", content=chunks(), headers={"Content-Type": "multipart/form-data; boundary=x"}
    )
    assert resp.status_code == 411


def test_upload_limit_answers_carry_cors_headers(monkeypatch, dummy_model):
    monkeypatch.setattr(app_main, "MAX_UPLOAD_BYTES", 10)
    origin = app_main.ALLOWED_ORIGINS[0]
    resp = client.post("/predict", files=_png_upload(), headers={"Origin": origin})
    assert resp.status_code == 413 and resp.headers["access-control-allow-origin"] == origin


# uvicorn --root-path /api puts "/api/predict" in scope["path"] and "/api" in scope["root_path"],
# and the router still matches /predict; _asgi_request builds that scope.
@pytest.mark.parametrize("root_path", ["/api", "/a/b"])
def test_upload_limits_apply_behind_a_root_path(monkeypatch, dummy_model, root_path):
    body, content_type = _multipart(_make_test_image())
    headers = [("Content-Type", content_type)]
    assert _asgi_request(body, headers, root_path=root_path)[0] == 200  # the route matches

    monkeypatch.setattr(app_main, "MAX_UPLOAD_BYTES", 1000)
    large, _ = _multipart(b"x" * 2000)
    status, _, out, received = _asgi_request(large, headers, root_path=root_path)
    assert status == 413 and "MAX_UPLOAD_BYTES=1000" in json.loads(out)["detail"]
    assert received == 0

    status, _, _, received = _asgi_request(body, headers, root_path=root_path, content_length=False)
    assert status == 411 and received == 0


@pytest.mark.parametrize(
    "path, root_path, expected",
    [
        ("/predict", "", "/predict"),
        ("/api/predict", "/api", "/predict"),
        ("/a/b/predict", "/a/b", "/predict"),
        ("/api", "/api", ""),
        ("/apiv2/predict", "/api", "/apiv2/predict"),  # not under the prefix: left as it is
        ("/predict", "/api", "/predict"),
    ],
)
def test_route_path_strips_the_root_path_like_the_router(path, root_path, expected):
    assert app_main.route_path({"path": path, "root_path": root_path}) == expected


# ============================================================
# Auth and rate limit, checked before the body is read
# ============================================================


@pytest.mark.parametrize("root_path", ["", "/api"])
@pytest.mark.parametrize("key", [None, "wrong"])
def test_unauthenticated_upload_is_refused_before_the_body_is_read(
    monkeypatch, dummy_model, root_path, key
):
    monkeypatch.setenv("API_KEY", "test-secret")
    body, content_type = _multipart(b"x" * 5_000_000)  # 5 MB, under MAX_UPLOAD_BYTES
    headers = [("Content-Type", content_type)] + ([("X-API-Key", key)] if key else [])
    status, _, out, received = _asgi_request(body, headers, root_path=root_path)
    assert status == 401 and json.loads(out)["detail"] == "Invalid or missing API key"
    assert received == 0  # the app answered from the headers

    # The same request with the key is read in full (and is not an image).
    headers = [("Content-Type", content_type), ("X-API-Key", "test-secret")]
    status, _, _, received = _asgi_request(body, headers, root_path=root_path)
    assert status == 400 and received == -(-len(body) // 65536)


def test_unconfigured_auth_refuses_uploads_before_the_body_is_read(monkeypatch, dummy_model):
    monkeypatch.delenv("AUTH_DISABLED")
    body, content_type = _multipart(_make_test_image())
    status, _, out, received = _asgi_request(body, [("Content-Type", content_type)])
    assert status == 503 and "API_KEY" in json.loads(out)["detail"] and received == 0


def test_auth_is_checked_before_the_upload_size(monkeypatch, dummy_model):
    """Without the key, an oversized upload gets 401, not a 413 that names the limit."""
    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.setattr(app_main, "MAX_UPLOAD_BYTES", 1000)
    body, content_type = _multipart(b"x" * 2000)
    status, _, _, received = _asgi_request(body, [("Content-Type", content_type)])
    assert status == 401 and received == 0


def test_rate_limit_is_checked_before_the_body_is_read(dummy_model):
    limit = app_main.RATE_LIMITS[("POST", "/predict")][0]
    allowed = limit.amount
    body, content_type = _multipart(_make_test_image())
    headers = [("Content-Type", content_type)]
    for _ in range(allowed):
        status, _, _, received = _asgi_request(body, headers)
        assert status == 200 and received == 1
    status, response_headers, out, received = _asgi_request(body, headers)
    assert status == 429 and received == 0
    assert json.loads(out)["detail"] == f"Rate limit exceeded: {limit}"  # "10 per 1 minute"
    assert int(response_headers[b"retry-after"]) >= 1
    # The limit is per client IP: another client is still served.
    assert _asgi_request(body, headers, client="203.0.113.8")[0] == 200


def test_requests_refused_before_the_limit_are_not_counted(monkeypatch, dummy_model):
    monkeypatch.setitem(app_main.RATE_LIMITS, ("POST", "/predict"), parse_many("2/minute"))
    monkeypatch.setenv("API_KEY", "test-secret")
    body, content_type = _multipart(_make_test_image())
    for _ in range(5):  # wrong key: 401, not counted
        assert _asgi_request(body, [("Content-Type", content_type)])[0] == 401
    monkeypatch.setattr(app_main, "MAX_UPLOAD_BYTES", 10)
    headers = [("Content-Type", content_type), ("X-API-Key", "test-secret")]
    for _ in range(5):  # too large: 413, not counted
        assert _asgi_request(body, headers)[0] == 413
    monkeypatch.setattr(app_main, "MAX_UPLOAD_BYTES", 1_000_000)
    assert [_asgi_request(body, headers)[0] for _ in range(3)] == [200, 200, 429]


def test_model_info_is_rate_limited_by_the_middleware(monkeypatch):
    monkeypatch.setitem(app_main.RATE_LIMITS, ("GET", "/model/info"), parse_many("2/minute"))
    codes = [client.get("/model/info").status_code for _ in range(3)]
    assert codes[2] == 429 and 429 not in codes[:2]
    assert "retry-after" in client.get("/model/info").headers


def test_the_route_dependency_repeats_the_key_check(monkeypatch):
    """Defence in depth: the routes refuse a bad key even if the middleware is not in front."""
    from fastapi import HTTPException

    monkeypatch.setenv("API_KEY", "test-secret")
    with pytest.raises(HTTPException) as refused:
        asyncio.run(app_main.verify_api_key("wrong"))
    assert refused.value.status_code == 401
    assert asyncio.run(app_main.verify_api_key("test-secret")) is None


def test_every_route_that_needs_the_key_is_checked_before_the_body():
    """RequestGate finds the model routes by method and path in RATE_LIMITS; a route with the
    key dependency that is missing there would be checked only after its body is read."""
    with_key = {
        (method, route.path)
        for route in app.routes
        if app_main.verify_api_key in [d.dependency for d in getattr(route, "dependencies", [])]
        for method in route.methods
    }
    assert with_key == set(app_main.RATE_LIMITS) == {("POST", "/predict"), ("GET", "/model/info")}


# ============================================================
# Observability: request IDs, request log, /metrics
# ============================================================


@pytest.fixture
def fresh_metrics(monkeypatch):
    monkeypatch.setattr(app_main, "metrics", app_main.Metrics())
    return app_main.metrics


@pytest.mark.parametrize(
    "incoming, kept",
    [
        (None, False),
        (b"abc-123.X_y", True),
        (b"0f" * 64, True),  # 128 characters
        (b"0f" * 64 + b"0", False),  # 129
        (b"", False),
        (b"two words", False),
        (b"id-\xc3\xa9", False),  # not ASCII
        (b'id"}{', False),
    ],
)
def test_request_id_is_kept_if_sane_or_generated(incoming, kept):
    headers = [("X-Request-ID", incoming)] if incoming is not None else []
    status, response_headers, _, _ = _asgi_request(b"", headers, path="/healthz", method="GET")
    request_id = response_headers[b"x-request-id"]
    assert status == 200
    if kept:
        assert request_id == incoming
    else:
        assert re.fullmatch(rb"[0-9a-f]{32}", request_id)  # uuid4().hex


def test_request_id_is_on_refusals_and_readable_by_browsers(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    origin = app_main.ALLOWED_ORIGINS[0]
    resp = client.post("/predict", files=_png_upload(), headers={"Origin": origin})
    assert resp.status_code == 401 and resp.headers["x-request-id"]
    assert "x-request-id" in resp.headers["access-control-expose-headers"].lower()


def test_one_structured_log_line_per_request(monkeypatch, caplog):
    monkeypatch.setenv("API_KEY", "test-secret")
    with caplog.at_level("INFO", logger="cv-inference.requests"):
        client.get("/healthz", headers={"X-Request-ID": "req-1"})
        client.post("/predict", files=_png_upload(), headers={"X-Request-ID": "req-2"})
    lines = [
        json.loads(r.getMessage()) for r in caplog.records if r.name == "cv-inference.requests"
    ]
    assert [
        (line["request_id"], line["method"], line["route"], line["status"]) for line in lines
    ] == [
        ("req-1", "GET", "/healthz", 200),
        ("req-2", "POST", "/predict", 401),
    ]
    assert all(line["duration_ms"] >= 0 for line in lines)


def test_an_unhandled_error_is_logged_and_its_500_carries_the_request_id(monkeypatch, caplog):
    def broken(**kwargs):
        raise RuntimeError("bug")

    monkeypatch.setattr(app_main, "HealthResponse", broken)
    with caplog.at_level("INFO", logger="cv-inference.requests"):
        resp = TestClient(app, raise_server_exceptions=False).get(
            "/healthz", headers={"X-Request-ID": "req-err"}
        )
    assert resp.status_code == 500 and resp.headers["x-request-id"] == "req-err"
    (line,) = [
        json.loads(r.getMessage()) for r in caplog.records if r.name == "cv-inference.requests"
    ]
    assert (line["request_id"], line["status"]) == ("req-err", 500)


def _metric_samples(text: str) -> dict[str, float]:
    return {
        line.rsplit(" ", 1)[0]: float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line and not line.startswith("#")
    }


def test_metrics_count_requests_by_route_method_and_status(monkeypatch, fresh_metrics):
    monkeypatch.setenv("API_KEY", "test-secret")
    client.get("/healthz")
    client.get("/healthz")
    client.post("/predict", files=_png_upload())  # 401 from the middleware: counted too
    client.get("/no/such/path")
    client.request("BREW", "/healthz")
    resp = client.get("/metrics")  # no key needed, like the probes
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain; version=0.0.4")
    samples = _metric_samples(resp.text)
    assert samples['http_requests_total{route="/healthz",method="GET",status="200"}'] == 2
    assert samples['http_requests_total{route="/predict",method="POST",status="401"}'] == 1
    # Unknown paths and methods share one label value each, so labels stay bounded.
    assert samples['http_requests_total{route="unmatched",method="GET",status="404"}'] == 1
    assert samples['http_requests_total{route="/healthz",method="OTHER",status="405"}'] == 1
    assert samples['http_request_duration_seconds_count{route="/healthz"}'] == 3
    assert samples['http_request_duration_seconds_bucket{route="/healthz",le="+Inf"}'] == 3
    assert "# TYPE http_request_duration_seconds histogram" in resp.text


def test_metrics_histogram_buckets_are_cumulative():
    m = app_main.Metrics()
    for seconds in (0.01, 0.3, 0.3, 100.0):  # 0.01 is in le="0.01": bounds are inclusive
        m.observe("/predict", "POST", 200, seconds)
    samples = _metric_samples(m.render())

    def bucket(le):
        return samples[f'http_request_duration_seconds_bucket{{route="/predict",le="{le}"}}']

    assert [bucket(le) for le in ("0.01", "0.25", "0.5", "60.0", "+Inf")] == [1, 1, 3, 3, 4]
    assert samples['http_request_duration_seconds_sum{route="/predict"}'] == pytest.approx(100.61)
    assert samples['http_request_duration_seconds_count{route="/predict"}'] == 4
    assert samples['http_requests_total{route="/predict",method="POST",status="200"}'] == 4


def test_metrics_follow_routes_behind_a_root_path(fresh_metrics):
    assert _asgi_request(b"", path="/healthz", method="GET", root_path="/api")[0] == 200
    status, _, out, _ = _asgi_request(b"", path="/metrics", method="GET", root_path="/api")
    assert status == 200
    samples = _metric_samples(out.decode())
    assert samples['http_requests_total{route="/healthz",method="GET",status="200"}'] == 1


# ============================================================
# Docker and CI files
# ============================================================


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "Dockerfile.gpu"])
@pytest.mark.parametrize("port, expected", [(None, "8080"), ("9000", "9000")])
def test_docker_command_listens_on_port(tmp_path, dockerfile, port, expected):
    cmd_line = next(
        line for line in (REPO_ROOT / dockerfile).read_text().splitlines() if line.startswith("CMD")
    )
    cmd = json.loads(cmd_line[len("CMD") :])
    assert cmd[:2] == ["sh", "-c"]
    fake = tmp_path / "uvicorn"  # stands in for uvicorn: prints its arguments
    fake.write_text('#!/bin/sh\necho "$@"\n')
    fake.chmod(0o755)
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}"}
    if port:
        env["PORT"] = port
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["app.main:app", "--host", "0.0.0.0", "--port", expected]


def test_ci_builds_and_smoke_tests_the_cpu_image():
    workflow = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "\n  docker:\n" in workflow and "run: ./scripts/smoke_test.sh" in workflow
    script = (REPO_ROOT / "scripts" / "smoke_test.sh").read_text()
    for step in ("docker build", "random_weights.py", "-e PORT=9000", "/healthz", "/predict"):
        assert step in script
    assert os.access(REPO_ROOT / "scripts" / "smoke_test.sh", os.X_OK)
    if shutil.which("bash"):
        subprocess.run(["bash", "-n", str(REPO_ROOT / "scripts" / "smoke_test.sh")], check=True)
