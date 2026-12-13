"""API tests.

The predict tests inject a tiny fake model into the lazy singleton so no
pretrained weights are downloaded and everything runs on CPU in milliseconds.
Tests that need torch skip cleanly when it is not installed.
"""

import io

import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    """Default every test to dev mode (no API key configured)."""
    monkeypatch.delenv("API_KEY", raising=False)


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


requires_model_stack = pytest.mark.skipif(
    not app_main.TORCH_AVAILABLE,
    reason="torch/torchvision not installed — model stack unavailable",
)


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


@pytest.fixture
def dummy_model(monkeypatch):
    """Install a trivial segmentation model into the lazy singleton."""
    if not app_main.TORCH_AVAILABLE:
        pytest.skip("torch/torchvision not installed — model stack unavailable")
    import torch
    from app import model as model_module

    class DummySeg(torch.nn.Module):
        def forward(self, x):
            n, _, h, w = x.shape
            logits = torch.zeros(n, len(model_module.VOC_CLASSES), h, w)
            logits[:, 0] = 1.0  # everything is "background"
            return {"out": logits}

    monkeypatch.setattr(model_module, "_model", DummySeg().eval())
    monkeypatch.setattr(model_module, "_device", torch.device("cpu"))
    monkeypatch.setattr(model_module, "_model_name", "dummy_seg")
    return model_module


def test_predict_returns_histogram(dummy_model):
    resp = client.post(
        "/predict",
        files={"file": ("test.png", _make_test_image(), "image/png")},
    )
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
