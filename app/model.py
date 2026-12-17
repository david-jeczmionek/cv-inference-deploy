"""Model management: lazy singleton loading, device selection, weight loading.

Design notes
------------
By default the model is loaded on the first /predict, not at import or
startup time. On serverless platforms (Cloud Run, Fargate with small task
sizes) this matters for two reasons:

1. The port opens within the startup-probe timeout, however long the
   weights take to download and load.
2. Cold-start latency: the platform considers the container "up" as soon as
   the port is open. Deferring the model load means /healthz responds
   immediately, and only the first /predict call pays the load cost.

The trade-off: a model that cannot load is found by the first request, not
by the rollout. Peak memory is the same either way.

WARM_START=true starts the load in a background thread at startup instead
(useful with min-instances > 0, so the first user request is fast). The port
still opens immediately and /readyz turns 200 once the model is in memory.
"""

import base64
import contextlib
import inspect
import io
import logging
import threading
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import segmentation as segmentation_models

from app.config import env_bool, env_int, env_list, env_str

logger = logging.getLogger("cv-inference")

# Labels of torchvision's pretrained segmentation weights (deeplabv3_*, fcn_*,
# lraspp_*): background plus the 20 Pascal VOC categories. torchvision trained
# them on the subset of COCO that contains those categories.
VOC_CLASSES: list[str] = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]

# ImageNet normalisation used by torchvision pretrained backbones.
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

# Inputs larger than this (longest side, pixels) are downscaled before
# inference to bound memory and latency.
MAX_SIDE = env_int("MAX_IMAGE_SIDE", 1024)

DEFAULT_MODEL_NAME = "deeplabv3_resnet50"
# The mask PNG stores one class index per 8-bit pixel.
MAX_MASK_CLASSES = 256
WEIGHT_SUFFIXES = (".ckpt", ".pth", ".pt")

# Optional cap on torch's intra-op threads. Unset keeps torch's default, which
# under a container CPU quota is the host core count.
_TORCH_THREADS = env_int("TORCH_NUM_THREADS", 0, minimum=0)
if _TORCH_THREADS:
    torch.set_num_threads(_TORCH_THREADS)

# Each concurrent forward pass holds its own activations, so memory and CPU
# scale with concurrency. Requests beyond the cap wait, then get a 503.
MAX_CONCURRENT_INFERENCES = env_int("MAX_CONCURRENT_INFERENCES", 1)
# TORCHSCRIPT=true serves the model compiled with torch.jit (scripted, frozen, optimised for
# inference) when it runs on the CPU. Speed and agreement with eager mode: results/latency.json.
TORCHSCRIPT = env_bool("TORCHSCRIPT")
INFERENCE_QUEUE_TIMEOUT_S = env_int("INFERENCE_QUEUE_TIMEOUT_S", 30)
_inference_slots = threading.BoundedSemaphore(MAX_CONCURRENT_INFERENCES)
# PyTorch's MPS backend is not safe for forward passes from several threads at once: without
# this lock, 2 or 4 threads hung or crashed the process (results/latency.json, mps_without_lock).
# On these devices the forward passes run one at a time, whatever MAX_CONCURRENT_INFERENCES says.
SERIAL_DEVICES = frozenset({"mps"})
_serial_forward = threading.Lock()


class InferenceBusy(RuntimeError):
    """All inference slots stayed taken for INFERENCE_QUEUE_TIMEOUT_S."""


def model_name() -> str:
    """Name of the torchvision segmentation factory to serve (MODEL_NAME)."""
    return env_str("MODEL_NAME", DEFAULT_MODEL_NAME)


def _resolve_factory(name: str) -> Callable[..., torch.nn.Module]:
    """Return the torchvision segmentation factory called ``name``.

    A plain getattr would also accept classes (``DeepLabV3``) and submodules
    (``deeplabv3``), which fail later with an unrelated TypeError on every
    request.
    """
    factory = getattr(segmentation_models, name, None)
    if name.startswith("_") or not inspect.isfunction(factory):
        valid = sorted(
            n
            for n in dir(segmentation_models)
            if not n.startswith("_") and inspect.isfunction(getattr(segmentation_models, n))
        )
        raise ValueError(
            f"Unknown torchvision segmentation model: {name!r}. Valid names: {', '.join(valid)}"
        )
    return factory


def _check_weights_path(weights_path: str) -> None:
    """Fail early when WEIGHTS_PATH is set but missing or has an unsupported suffix."""
    if weights_path:
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"WEIGHTS_PATH does not exist: {path}")
        if path.suffix not in WEIGHT_SUFFIXES:
            raise ValueError(
                f"Unsupported weight format: {path.suffix} "
                f"(expected one of {', '.join(WEIGHT_SUFFIXES)})"
            )


def _class_names() -> list[str]:
    """Label list of the served model, from NUM_CLASSES / CLASS_NAMES.

    A fine-tuned checkpoint usually has its own label set, so the head size
    and the names reported by the API must follow it rather than VOC.
    CLASS_NAMES wins when set; otherwise 21 classes get the VOC names and any
    other count gets "0", "1", ...
    """
    names = env_list("CLASS_NAMES")
    num_classes = env_int("NUM_CLASSES", len(names) or len(VOC_CLASSES))
    if names and len(names) != num_classes:
        raise ValueError(f"CLASS_NAMES has {len(names)} entries but NUM_CLASSES is {num_classes}")
    if num_classes > MAX_MASK_CLASSES:
        raise ValueError(
            f"NUM_CLASSES is {num_classes}; the mask PNG is 8-bit, so at most {MAX_MASK_CLASSES}"
        )
    if names:
        if len(set(names)) != len(names):
            raise ValueError("CLASS_NAMES contains duplicate names; the histogram is keyed by name")
        return names
    if num_classes == len(VOC_CLASSES):
        return list(VOC_CLASSES)
    return [str(i) for i in range(num_classes)]


CLASS_NAMES: list[str] = _class_names()

# A bad MODEL_NAME, WEIGHTS_PATH or WARM_START stops startup, in lazy mode too.
_resolve_factory(model_name())
_check_weights_path(env_str("WEIGHTS_PATH"))
env_bool("WARM_START")

# ============================================================
# Lazy singleton state
# ============================================================

_model: torch.nn.Module | None = None
_device: torch.device | None = None
_model_name: str | None = None
_lock = threading.Lock()
_warm_thread: threading.Thread | None = None
_warm_failed = False
_load_error: str | None = None


def select_device() -> torch.device:
    """Pick the best available device: CUDA > Apple MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_weights(
    model: torch.nn.Module, weights_path: str, device: torch.device
) -> torch.nn.Module:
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

    Checkpoints are read with ``weights_only=True``, so only tensors and plain
    containers are unpickled. A Lightning checkpoint that stores other Python
    objects fails to load; re-save the state dict with ``torch.save``. The
    head must match NUM_CLASSES (21 for the bundled VOC labels).

    The bundled demo uses pretrained torchvision weights and never calls
    this; it is the extension point for serving your own fine-tuned model
    (set WEIGHTS_PATH in the environment).
    """
    path = Path(weights_path)
    if not path.exists():
        raise FileNotFoundError(f"Weights file not found: {path}")
    _check_weights_path(weights_path)

    checkpoint = torch.load(str(path), map_location=device, weights_only=True)

    state_dict = checkpoint
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model"):
            if isinstance(checkpoint.get(key), dict):
                state_dict = checkpoint[key]
                break

    if path.suffix == ".ckpt":
        # Strip the LightningModule attribute prefix if present
        state_dict = {
            (k[len("model.") :] if k.startswith("model.") else k): v for k, v in state_dict.items()
        }

    model_keys = set(model.state_dict())
    aux_keys = {k for k in state_dict if k.startswith("aux_classifier.") and k not in model_keys}
    if aux_keys:
        state_dict = {k: v for k, v in state_dict.items() if k not in aux_keys}
        logger.info(
            "Ignoring %d aux_classifier.* tensors (auxiliary training head, not used at inference)",
            len(aux_keys),
        )

    model.load_state_dict(state_dict)
    logger.info("Loaded custom weights from %s", path)
    return model


def get_model() -> torch.nn.Module:
    """Return the model, loading it on first use (thread-safe lazy singleton)."""
    global _model, _load_error
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:  # double-checked locking
            return _model
        try:
            return _load_model()
        except Exception as e:
            _load_error = f"{type(e).__name__}"
            raise


def _load_model() -> torch.nn.Module:
    """Build and load the model; called with ``_lock`` held."""
    global _model, _device, _model_name, _load_error
    name = model_name()
    factory = _resolve_factory(name)

    device = select_device()
    logger.info("Loading model %s on %s ...", name, device)

    weights_path = env_str("WEIGHTS_PATH")
    if weights_path:
        # Custom fine-tuned weights: build the architecture with the
        # checkpoint's head size and no pretrained weights, then load.
        model = factory(weights=None, weights_backbone=None, num_classes=len(CLASS_NAMES))
        model = load_weights(model, weights_path, device)
    else:
        # Demo default: public pretrained torchvision checkpoint.
        if len(CLASS_NAMES) != len(VOC_CLASSES):
            raise ValueError(
                f"NUM_CLASSES/CLASS_NAMES give {len(CLASS_NAMES)} classes, but "
                f"the pretrained weights have {len(VOC_CLASSES)}; set "
                "WEIGHTS_PATH to serve a checkpoint with a different head."
            )
        model = factory(weights="DEFAULT")
        # The auxiliary head is training-only but torchvision still runs it
        # on every eval forward pass.
        if getattr(model, "aux_classifier", None) is not None:
            model.aux_classifier = None

    model.eval()
    model.to(device)
    if TORCHSCRIPT:
        if device.type == "cpu":
            model = to_torchscript(model)
        else:
            logger.warning("TORCHSCRIPT applies to the CPU only; serving eager on %s", device)
    if device.type in SERIAL_DEVICES and MAX_CONCURRENT_INFERENCES > 1:
        logger.warning(
            "%s runs one forward pass at a time; MAX_CONCURRENT_INFERENCES=%d only lets requests "
            "queue for it",
            device,
            MAX_CONCURRENT_INFERENCES,
        )

    _device = device
    _model_name = name
    _model = model
    _load_error = None
    logger.info("Model %s ready on %s", name, device)
    return _model


def to_torchscript(model: torch.nn.Module) -> torch.jit.ScriptModule:
    """The eval-mode model scripted, frozen (weights folded in as constants)
    and passed through optimize_for_inference. Scripting keeps the input size
    dynamic, unlike tracing. torch 2.x marks torch.jit as deprecated in favour
    of torch.compile and torch.export, so that warning is silenced here."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*torch\.jit\.\w+. is deprecated")
        scripted = torch.jit.script(model)
        return torch.jit.optimize_for_inference(torch.jit.freeze(scripted))


def is_loaded() -> bool:
    """True once the model is in memory."""
    return _model is not None


def model_info() -> dict:
    return {
        "model_name": _model_name or model_name(),
        "loaded": is_loaded(),
        "device": str(_device) if _device is not None else None,
        "num_classes": len(CLASS_NAMES),
        "classes": list(CLASS_NAMES),
        "max_image_side": MAX_SIDE,
    }


def warm_start_requested() -> bool:
    """True when WARM_START asks for a background load at startup."""
    return env_bool("WARM_START")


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
        except Exception:  # broad on purpose: log it; /predict retries the load
            _warm_failed = True
            logger.exception("Warm start failed; the model will load on the first /predict instead")

    _warm_thread = threading.Thread(target=_load, name="warm-start", daemon=True)
    _warm_thread.start()
    return _warm_thread


def not_ready_reason() -> str:
    """Why the model is not in memory yet, for the /readyz body."""
    if _warm_thread is not None and _warm_thread.is_alive():
        return "model loading in the background (WARM_START)"
    if _warm_failed:
        return "warm start failed (see server logs); the model loads on the first /predict"
    if _load_error:
        return f"last model load failed ({_load_error}; see server logs); /predict retries it"
    return "model not loaded yet; it loads on the first /predict"


# ============================================================
# Inference
# ============================================================


def _preprocess(image: Image.Image) -> tuple[torch.Tensor, tuple[int, int]]:
    """RGB-convert, bound size, normalise to an NCHW float tensor."""
    if image.mode != "RGB":  # convert() copies even an RGB image: a second full-size copy
        image = image.convert("RGB")
    w, h = image.size
    if max(w, h) > MAX_SIDE:
        scale = MAX_SIDE / max(w, h)
        image = image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - np.array(_IMAGENET_MEAN, dtype=np.float32)) / np.array(
        _IMAGENET_STD, dtype=np.float32
    )
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor, image.size


def _voc_palette() -> list[int]:
    """Pascal VOC devkit colour map: class 0 is black, neighbours differ clearly."""
    palette: list[int] = []
    for i in range(MAX_MASK_CLASSES):
        r = g = b = 0
        c = i
        for j in range(8):
            r |= ((c >> 0) & 1) << (7 - j)
            g |= ((c >> 1) & 1) << (7 - j)
            b |= ((c >> 2) & 1) << (7 - j)
            c >>= 3
        palette.extend([r, g, b])
    return palette


def _mask_to_png_base64(class_map: np.ndarray) -> str:
    """Encode a HxW uint8 class-index map as a palettised PNG, base64-encoded."""
    mask = Image.fromarray(class_map.astype(np.uint8), mode="P")
    # Preview palette only (Pascal VOC colour map); pixel values are class indices.
    mask.putpalette(_voc_palette())
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@contextlib.contextmanager
def inference_slot():
    """Hold one of the MAX_CONCURRENT_INFERENCES slots for the block.

    Raises InferenceBusy when no slot frees up within INFERENCE_QUEUE_TIMEOUT_S. /predict decodes
    the upload inside the slot as well, so decoded images are bounded by the slots too.
    """
    if not _inference_slots.acquire(timeout=INFERENCE_QUEUE_TIMEOUT_S):
        raise InferenceBusy("all inference slots are busy")
    try:
        yield
    finally:
        _inference_slots.release()


def run(image: Image.Image, include_mask: bool = False) -> dict:
    """Run segmentation on a PIL image, for a caller that holds an inference_slot().

    The result's inference_ms covers preprocessing, the forward pass and the mask, not the wait
    for a slot or the decoding of the upload.
    """
    start = time.perf_counter()
    result = _predict(image, include_mask)
    result["inference_ms"] = (time.perf_counter() - start) * 1000.0
    return result


def predict(image: Image.Image, include_mask: bool = False) -> dict:
    """Run segmentation on a PIL image, at most MAX_CONCURRENT_INFERENCES at a time (run() inside
    an inference_slot()). Raises InferenceBusy when no slot frees up in time."""
    with inference_slot():
        return run(image, include_mask)


@torch.inference_mode()
def _predict(image: Image.Image, include_mask: bool) -> dict:
    """Run segmentation on a PIL image.

    Returns a dict with the class histogram (fraction of pixels per detected
    class), image size actually processed, and optionally the class mask as a
    base64 PNG.
    """
    model = get_model()
    tensor, (w, h) = _preprocess(image)
    serial = _device.type in SERIAL_DEVICES
    with _serial_forward if serial else contextlib.nullcontext():
        output = model(tensor.to(_device))["out"]  # [1, C, H, W] logits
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
