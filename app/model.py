"""Model management: lazy singleton loading, device selection, weight loading.

Design notes
------------
By default the model is loaded on the first /predict, not at import or
startup time. On serverless platforms (Cloud Run, Fargate with small task
sizes) this matters for two reasons:

1. Startup memory spikes: loading a large model during container boot can
   OOM the instance before the health check ever passes.
2. Cold-start latency: the platform considers the container "up" as soon as
   the port is open. Deferring the model load means /healthz responds
   immediately, and only the first /predict call pays the load cost.

WARM_START=true starts the load in a background thread at startup instead
(useful with min-instances > 0, so the first user request is fast). The port
still opens immediately and /readyz turns 200 once the model is in memory.
"""

import base64
import io
import logging
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.models import segmentation as segmentation_models

from app.config import env_int, env_list

logger = logging.getLogger("cv-inference")

# Labels of torchvision's pretrained segmentation weights (deeplabv3_*, fcn_*,
# lraspp_*): background plus the 20 Pascal VOC categories. torchvision trained
# them on the subset of COCO that contains those categories.
VOC_CLASSES: List[str] = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
    "car", "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

# ImageNet normalisation used by torchvision pretrained backbones.
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

# Inputs larger than this (longest side, pixels) are downscaled before
# inference to bound memory and latency.
MAX_SIDE = env_int("MAX_IMAGE_SIDE", 1024)


def _class_names() -> List[str]:
    """Label list of the served model, from NUM_CLASSES / CLASS_NAMES.

    A fine-tuned checkpoint usually has its own label set, so the head size
    and the names reported by the API must follow it rather than VOC.
    CLASS_NAMES wins when set; otherwise 21 classes get the VOC names and any
    other count gets "0", "1", ...
    """
    names = env_list("CLASS_NAMES")
    num_classes = env_int("NUM_CLASSES", len(names) or len(VOC_CLASSES))
    if names and len(names) != num_classes:
        raise ValueError(
            f"CLASS_NAMES has {len(names)} entries but NUM_CLASSES is {num_classes}")
    if names:
        return names
    if num_classes == len(VOC_CLASSES):
        return list(VOC_CLASSES)
    return [str(i) for i in range(num_classes)]


CLASS_NAMES: List[str] = _class_names()

# ============================================================
# Lazy singleton state
# ============================================================

_model: Optional[torch.nn.Module] = None
_device: Optional[torch.device] = None
_model_name: Optional[str] = None
_lock = threading.Lock()
_warm_thread: Optional[threading.Thread] = None
_warm_failed = False


def select_device() -> torch.device:
    """Pick the best available device: CUDA > Apple MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_weights(model: torch.nn.Module, weights_path: str,
                 device: torch.device) -> torch.nn.Module:
    """Load weights from a .ckpt (PyTorch Lightning) or .pth file.

    Lightning checkpoints wrap the state dict under a "state_dict" key and
    prefix parameter names with the attribute name of the wrapped module
    (commonly "model."). A .pth file is either the state dict itself or a
    dict holding it under "state_dict" or "model" (the layout written by
    torchvision's reference training script). This utility normalises these
    so the same call site handles all of them.

    Fine-tunes started from torchvision's pretrained weights carry the
    auxiliary training head (aux_classifier.*). It is not used at inference,
    so its tensors are dropped when the target model has no such head.

    The bundled demo uses pretrained torchvision weights and never calls
    this; it is the extension point for serving your own fine-tuned model
    (set WEIGHTS_PATH in the environment).
    """
    path = Path(weights_path)
    if not path.exists():
        raise FileNotFoundError(f"Weights file not found: {path}")
    if path.suffix not in (".ckpt", ".pth"):
        raise ValueError(
            f"Unsupported weight format: {path.suffix} (expected .ckpt or .pth)")

    checkpoint = torch.load(str(path), map_location=device)

    state_dict = checkpoint
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model"):
            if isinstance(checkpoint.get(key), dict):
                state_dict = checkpoint[key]
                break

    if path.suffix == ".ckpt":
        # Strip the LightningModule attribute prefix if present
        state_dict = {
            (k[len("model."):] if k.startswith("model.") else k): v
            for k, v in state_dict.items()
        }

    model_keys = set(model.state_dict())
    aux_keys = {k for k in state_dict
                if k.startswith("aux_classifier.") and k not in model_keys}
    if aux_keys:
        state_dict = {k: v for k, v in state_dict.items() if k not in aux_keys}
        logger.info("Ignoring %d aux_classifier.* tensors (auxiliary training "
                    "head, not used at inference)", len(aux_keys))

    model.load_state_dict(state_dict)
    logger.info("Loaded custom weights from %s", path)
    return model


def get_model() -> torch.nn.Module:
    """Return the model, loading it on first use (thread-safe lazy singleton)."""
    global _model, _device, _model_name
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:  # double-checked locking
            return _model

        name = os.environ.get("MODEL_NAME", "deeplabv3_resnet50")
        factory = getattr(segmentation_models, name, None)
        if factory is None:
            raise ValueError(
                f"Unknown torchvision segmentation model: {name!r}. "
                "See torchvision.models.segmentation for valid names.")

        device = select_device()
        logger.info("Loading model %s on %s ...", name, device)

        weights_path = os.environ.get("WEIGHTS_PATH", "")
        if weights_path:
            # Custom fine-tuned weights: build the architecture with the
            # checkpoint's head size and no pretrained weights, then load.
            model = factory(weights=None, weights_backbone=None,
                            num_classes=len(CLASS_NAMES))
            model = load_weights(model, weights_path, device)
        else:
            # Demo default: public pretrained torchvision checkpoint.
            if len(CLASS_NAMES) != len(VOC_CLASSES):
                raise ValueError(
                    f"NUM_CLASSES/CLASS_NAMES give {len(CLASS_NAMES)} classes, but "
                    f"the pretrained weights have {len(VOC_CLASSES)}; set "
                    "WEIGHTS_PATH to serve a checkpoint with a different head.")
            model = factory(weights="DEFAULT")

        model.eval()
        model.to(device)

        _device = device
        _model_name = name
        _model = model
        logger.info("Model %s ready on %s", name, device)
    return _model


def is_loaded() -> bool:
    return _model is not None


def model_info() -> Dict:
    return {
        "model_name": _model_name or os.environ.get("MODEL_NAME", "deeplabv3_resnet50"),
        "loaded": is_loaded(),
        "device": str(_device) if _device is not None else None,
        "num_classes": len(CLASS_NAMES),
        "classes": list(CLASS_NAMES),
        "max_image_side": MAX_SIDE,
    }


def warm_start_requested() -> bool:
    return os.environ.get("WARM_START", "").strip().lower() in ("1", "true", "yes")


def start_background_load() -> threading.Thread:
    """Load the model in a daemon thread (used for WARM_START).

    uvicorn runs the app's lifespan before it binds the port, so loading
    inline there would leave /healthz unreachable for the whole download and
    build. From a thread the port opens at once, /readyz reports 503 until
    the model is in memory, and a /predict that arrives mid-load waits on
    the same lock instead of loading a second copy.
    """
    global _warm_thread

    def _load() -> None:
        global _warm_failed
        try:
            get_model()
        except Exception:  # noqa: BLE001 — log it; /predict retries the load
            _warm_failed = True
            logger.exception(
                "Warm start failed; the model will load on the first /predict instead")

    _warm_thread = threading.Thread(target=_load, name="warm-start", daemon=True)
    _warm_thread.start()
    return _warm_thread


def not_ready_reason() -> str:
    """Why the model is not in memory yet, for the /readyz body."""
    if _warm_thread is not None and _warm_thread.is_alive():
        return "model loading in the background (WARM_START)"
    if _warm_failed:
        return "warm start failed (see server logs); the model loads on the first /predict"
    return "model not loaded yet; it loads on the first /predict"


# ============================================================
# Inference
# ============================================================

def _preprocess(image: Image.Image) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """RGB-convert, bound size, normalise → NCHW float tensor."""
    image = image.convert("RGB")
    w, h = image.size
    if max(w, h) > MAX_SIDE:
        scale = MAX_SIDE / max(w, h)
        image = image.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                             Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - np.array(_IMAGENET_MEAN, dtype=np.float32)) \
        / np.array(_IMAGENET_STD, dtype=np.float32)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor, image.size


def _mask_to_png_base64(class_map: np.ndarray) -> str:
    """Encode a HxW uint8 class-index map as a palettised PNG, base64-encoded."""
    mask = Image.fromarray(class_map.astype(np.uint8), mode="P")
    # Simple deterministic palette: spread class indices across hues.
    palette = []
    for i in range(256):
        palette.extend([(i * 37) % 256, (i * 97) % 256, (i * 163) % 256])
    palette[0:3] = [0, 0, 0]  # background = black
    mask.putpalette(palette)
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@torch.no_grad()
def predict(image: Image.Image, include_mask: bool = False) -> Dict:
    """Run segmentation on a PIL image.

    Returns a dict with the class histogram (fraction of pixels per detected
    class), image size actually processed, and optionally the class mask as a
    base64 PNG.
    """
    model = get_model()
    tensor, (w, h) = _preprocess(image)
    tensor = tensor.to(_device)

    output = model(tensor)["out"]           # [1, C, H, W] logits
    class_map = output.argmax(dim=1).squeeze(0).cpu().numpy()  # [H, W]

    total = class_map.size
    histogram = {}
    for class_id in np.unique(class_map):
        name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id)
        histogram[name] = round(float(np.sum(class_map == class_id)) / total, 4)

    result = {
        "width": w,
        "height": h,
        "class_histogram": histogram,
        "mask_png_base64": None,
    }
    if include_mask:
        result["mask_png_base64"] = _mask_to_png_base64(class_map)
    return result
