"""API tests.

The predict tests inject a tiny fake model into the lazy singleton so no
pretrained weights are downloaded and everything runs on CPU in milliseconds.
The checkpoint test builds a small torchvision model with random weights
(no download). Tests that need torch skip cleanly when it is not installed.
"""

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app.config import env_int, env_list
from app.main import app

client = TestClient(app)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    """Default every test to dev mode (no API key configured)."""
    monkeypatch.delenv("API_KEY", raising=False)


@pytest.fixture(autouse=True)
def reset_rate_limits():
    """The limiter keeps counts in memory; start every test with a clean slate."""
    app_main.limiter.reset()


requires_model_stack = pytest.mark.skipif(
    not app_main.TORCH_AVAILABLE,
    reason="torch/torchvision not installed — model stack unavailable",
)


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
    proc = subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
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
        pytest.skip("torch/torchvision not installed — model stack unavailable")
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
    assert np.all(np.asarray(mask) == 0)      # class index 0 = background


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
    from limits import parse_many

    allowed = parse_many(app_main.PREDICT_RATE_LIMIT)[0].amount
    codes = [client.post("/predict", files=_png_upload()).status_code
             for _ in range(allowed + 1)]
    assert codes == [200] * allowed + [429]


def test_predict_413_above_pixel_cap(monkeypatch, dummy_model):
    monkeypatch.setattr(app_main, "MAX_IMAGE_PIXELS", 32 * 24 - 1)
    resp = client.post("/predict", files=_png_upload(32, 24))
    assert resp.status_code == 413


def test_predict_500_hides_exception_text(monkeypatch, dummy_model):
    def broken_predict(*args, **kwargs):
        raise RuntimeError("secret /srv/path/weights.pth")

    monkeypatch.setattr(dummy_model, "predict", broken_predict)
    resp = client.post("/predict", files=_png_upload())
    assert resp.status_code == 500
    assert "/srv/path" not in resp.json()["detail"]


def test_endpoints_503_without_model_stack(monkeypatch):
    monkeypatch.setattr(app_main, "TORCH_AVAILABLE", False)
    monkeypatch.setattr(app_main, "MODEL_IMPORT_ERROR", "ImportError: No module named 'torch'")
    resp = client.get("/readyz")
    assert resp.status_code == 503
    assert "No module named 'torch'" in resp.json()["detail"]
    assert client.get("/model/info").status_code == 503
    resp = client.post("/predict", files=_png_upload())
    assert resp.status_code == 503
    assert "No module named 'torch'" in resp.json()["detail"]


# ============================================================
# CORS
# ============================================================

def test_cors_preflight_allowed_origin():
    origin = app_main.ALLOWED_ORIGINS[0]
    resp = client.options("/predict", headers={
        "Origin": origin, "Access-Control-Request-Method": "POST"})
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == origin


def test_cors_preflight_disallowed_origin():
    resp = client.options("/predict", headers={
        "Origin": "https://not-allowed.example.com", "Access-Control-Request-Method": "POST"})
    assert resp.status_code == 400
    assert "access-control-allow-origin" not in resp.headers


# ============================================================
# Model loading: lazy, warm start, custom checkpoints
# ============================================================

@pytest.fixture
def fresh_model_state(monkeypatch):
    """Empty lazy singleton on CPU; everything is restored after the test."""
    if not app_main.TORCH_AVAILABLE:
        pytest.skip("torch/torchvision not installed — model stack unavailable")
    import torch
    from app import model as model_module

    for name, value in [("_model", None), ("_device", None), ("_model_name", None),
                        ("_warm_thread", None), ("_warm_failed", False)]:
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
        tmp_path, monkeypatch, fresh_model_state, wrap):
    """A fine-tune started from torchvision's pretrained weights carries
    aux_classifier.* tensors and usually has its own class count."""
    import torch
    from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

    torch.manual_seed(0)
    src = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None,
                                       num_classes=3, aux_loss=True)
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
    if suffix == ".ckpt":     # Lightning: nested and prefixed with the module attribute
        state = {"state_dict": {f"model.{k}": v for k, v in state.items()}, "epoch": 3}
    elif wrap:
        state = {"state_dict": state}
    path = tmp_path / f"weights{suffix}"
    torch.save(state, path)

    dst = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.Conv2d(4, 2, 1))
    model_module.load_weights(dst, str(path), torch.device("cpu"))
    for a, b in zip(src.state_dict().values(), dst.state_dict().values()):
        assert torch.equal(a, b)


@requires_model_stack
def test_load_weights_rejects_unknown_suffix(tmp_path):
    import torch
    from app import model as model_module

    path = tmp_path / "weights.bin"
    torch.save({}, path)
    with pytest.raises(ValueError):
        model_module.load_weights(torch.nn.Linear(1, 1), str(path), torch.device("cpu"))
