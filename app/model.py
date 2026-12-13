"""Model management: lazy singleton loading, device selection, weight loading.

Design notes
------------
The model is loaded lazily on the *first request*, not at import or startup
time. On serverless platforms (Cloud Run, Fargate with small task sizes) this
matters for two reasons:

1. Startup memory spikes: loading a large model during container boot can
   OOM the instance before the health check ever passes.
2. Cold-start latency: the platform considers the container "up" as soon as
   the port is open. Deferring the model load means /healthz responds
   immediately, and only the first /predict call pays the load cost.

Set WARM_START=true to opt into eager loading instead (useful when you run
with min-instances > 0 and want the first user request to be fast).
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

logger = logging.getLogger("cv-inference")

# Pascal VOC class names — what torchvision's pretrained segmentation
# models (deeplabv3_*, fcn_*, lraspp_*) predict.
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
MAX_SIDE = int(os.environ.get("MAX_IMAGE_SIDE", "1024"))

# ============================================================
# Lazy singleton state
# ============================================================

_model: Optional[torch.nn.Module] = None
_device: Optional[torch.device] = None
_model_name: Optional[str] = None
_lock = threading.Lock()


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
    """Load weights from a .ckpt (PyTorch Lightning) or .pth (raw state dict) file.

    Lightning checkpoints wrap the state dict under a "state_dict" key and
    prefix parameter names with the attribute name of the wrapped module
    (commonly "model."). Raw .pth files are the state dict itself. This
    utility normalises both so the same call site handles either format.

    The bundled demo uses pretrained torchvision weights and never calls
    this — it is the extension point for serving your own fine-tuned model
    (set WEIGHTS_PATH in the environment).
    """
    path = Path(weights_path)
    if not path.exists():
        raise FileNotFoundError(f"Weights file not found: {path}")

    checkpoint = torch.load(str(path), map_location=device)

    if path.suffix == ".ckpt":
        # PyTorch Lightning checkpoint: state dict nested under "state_dict"
        state_dict = (checkpoint.get("state_dict", checkpoint)
                      if isinstance(checkpoint, dict) else checkpoint)
        # Strip the LightningModule attribute prefix if present
        state_dict = {
            (k[len("model."):] if k.startswith("model.") else k): v
            for k, v in state_dict.items()
        }
    elif path.suffix == ".pth":
        # Plain state dict, or a manually saved dict with a "state_dict" key
        state_dict = (checkpoint.get("state_dict", checkpoint)
                      if isinstance(checkpoint, dict) else checkpoint)
    else:
        raise ValueError(
            f"Unsupported weight format: {path.suffix} (expected .ckpt or .pth)")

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
            # Custom fine-tuned weights: build architecture without
            # pretrained weights, then load the checkpoint.
            model = factory(weights=None, weights_backbone=None)
            model = load_weights(model, weights_path, device)
        else:
            # Demo default: public pretrained torchvision checkpoint.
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
        "num_classes": len(VOC_CLASSES),
        "classes": VOC_CLASSES,
        "max_image_side": MAX_SIDE,
    }


def warm_start_if_requested() -> None:
    """Eagerly load the model when WARM_START is truthy. Called at startup."""
    if os.environ.get("WARM_START", "").lower() in ("1", "true", "yes"):
        logger.info("WARM_START enabled — loading model at startup")
        get_model()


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
        name = VOC_CLASSES[class_id] if class_id < len(VOC_CLASSES) else str(class_id)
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
