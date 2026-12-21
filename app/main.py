"""FastAPI application: health/readiness probes, an authenticated and
rate-limited segmentation endpoint, and a clear 503 when the model stack is
missing.

Design notes
------------
- Missing torch: the model module is imported in a try/except behind
  TORCH_AVAILABLE. If torch/torchvision cannot be imported (ImportError, or
  OSError when a native library fails to load), the app still starts and the
  model endpoints return 503 instead of the service crash-looping. The
  import error is logged, not returned to clients. Configuration errors
  (e.g. MAX_IMAGE_SIDE=abc) are not caught: they stop startup with a clear
  message.
- Liveness vs readiness: /healthz says "process is up" (always 200),
  /readyz says "model is in memory" (503 until then). Point startup and
  liveness probes at /healthz. Gate traffic on /readyz only with
  WARM_START=true: in the default lazy mode the model loads on the first
  /predict, so an instance held out of rotation until /readyz is 200 would
  never receive that request. In lazy mode /readyz is a monitoring signal.
- API key auth that fails closed: when API_KEY is set, X-API-Key must
  match; when it is unset, the model routes answer 503 unless
  AUTH_DISABLED=true (local development, logged as a warning at startup).
- Upload size: a POST /predict without Content-Length (411) or with more
  than MAX_UPLOAD_BYTES (413) is refused by a middleware before the body is
  read; the multipart parser would otherwise spool any upload to disk first.
- CORS allowlist from ALLOWED_ORIGINS; defaults to localhost dev ports, not
  "*".
"""

import logging
import os
import secrets
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from limits import parse_many
from PIL import Image, ImageOps, UnidentifiedImageError
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.types import ASGIApp, Receive, Scope, Send

from app import __version__
from app.config import env_bool, env_int, env_list, env_str
from app.schemas import (
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
    ReadyResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("cv-inference")

# ============================================================
# Model stack (optional: the app starts without torch)
# ============================================================

TORCH_AVAILABLE = False
MODEL_IMPORT_ERROR: str | None = None
try:
    from app import model as model_module

    TORCH_AVAILABLE = True
except (ImportError, OSError) as e:
    model_module = None
    MODEL_IMPORT_ERROR = f"{type(e).__name__}: {e}"
    logger.warning("Model stack not available, inference disabled: %s", MODEL_IMPORT_ERROR)


def _unavailable_detail() -> str:
    """Client-facing 503 text; the import error itself stays in the server log."""
    return "Inference unavailable: the model stack failed to import; see the server logs"


# ============================================================
# Limits
# ============================================================

PREDICT_RATE_LIMIT = env_str("PREDICT_RATE_LIMIT", "10/minute")
INFO_RATE_LIMIT = env_str("INFO_RATE_LIMIT", "60/minute")
for _value in (PREDICT_RATE_LIMIT, INFO_RATE_LIMIT):
    parse_many(_value)  # malformed limit strings fail at startup, not per request

# Decoding is bounded separately from inference: MAX_IMAGE_SIDE only applies
# after the full-resolution image is in memory (about 3 bytes per pixel).
MAX_IMAGE_PIXELS = env_int("MAX_IMAGE_PIXELS", 50_000_000)
# Switch off Pillow's fixed decompression-bomb cap (~179 Mpx): the check below
# uses the same header size, so MAX_IMAGE_PIXELS is the only limit and its
# message is the one clients see.
Image.MAX_IMAGE_PIXELS = None
# Request body limit for /predict, checked from Content-Length before the body is read.
MAX_UPLOAD_BYTES = env_int("MAX_UPLOAD_BYTES", 50_000_000)
env_bool("AUTH_DISABLED")  # read per request (verify_api_key); parsed here so a typo stops startup

limiter = Limiter(key_func=get_remote_address)

# ============================================================
# API key authentication (fails closed unless AUTH_DISABLED=true)
# ============================================================

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str | None = Depends(_api_key_header)) -> None:
    """Enforce X-API-Key when API_KEY is configured. Without a key, refuse
    the request (503: the server is not configured) unless AUTH_DISABLED is
    true, so a deployment that lost its secret does not serve unauthenticated.

    Reading the env vars per-request (rather than at import time) keeps the
    dependency testable and lets the key be rotated without code changes.
    The comparison is constant-time so response timing does not reveal how
    much of a guessed key was right.
    """
    configured = os.environ.get("API_KEY", "")
    if not configured:
        if env_bool("AUTH_DISABLED"):
            return  # local development: auth switched off explicitly
        raise HTTPException(
            503, "Authentication is not configured: set API_KEY, or AUTH_DISABLED=true locally"
        )
    if not secrets.compare_digest((api_key or "").encode(), configured.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# ============================================================
# App + middleware
# ============================================================


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warn when auth is off; with WARM_START=true, start the model load.

    The load runs in a background thread: uvicorn binds the port only after
    the lifespan startup returns, so loading inline would make /healthz
    unreachable until the model is in memory.
    """
    if os.environ.get("API_KEY"):
        logger.info("API_KEY is set: X-API-Key is required")
    elif env_bool("AUTH_DISABLED"):
        logger.warning("AUTH_DISABLED=true and no API_KEY: authentication is off (development)")
    else:
        logger.error("API_KEY is not set: /predict and /model/info answer 503 until it is")
    if TORCH_AVAILABLE and model_module.warm_start_requested():
        logger.info("WARM_START enabled: loading the model in a background thread")
        model_module.start_background_load()
    yield


app = FastAPI(
    title="CV Inference API",
    description="Template service for serving PyTorch computer-vision models",
    version=__version__,
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


def route_path(scope: Scope) -> str:
    """The path the router matches: scope["path"] without the root_path prefix.

    uvicorn --root-path /api puts "/api/predict" in scope["path"] and "/api" in
    scope["root_path"], and Starlette's router strips the prefix before matching. This does the
    same (Starlette's own helper is private, so it is not imported)."""
    path: str = scope["path"]
    root_path: str = scope.get("root_path", "")
    if root_path and path.startswith(root_path):
        if path == root_path:
            return ""
        if path[len(root_path)] == "/":
            return path[len(root_path) :]
    return path


class UploadLimit:
    """Refuses a POST /predict before its body is read: 411 without a
    Content-Length (a chunked upload has none), 413 above MAX_UPLOAD_BYTES.
    The ASGI server delivers at most Content-Length bytes of body, so the
    header bounds what the multipart parser can spool to disk."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] == "http"
            and scope["method"] == "POST"
            and route_path(scope) == "/predict"
        ):
            length = dict(scope["headers"]).get(b"content-length")
            if length is None:
                status, detail = 411, "Content-Length is required"
            elif not length.isdigit():
                status, detail = 400, "Invalid Content-Length"
            elif int(length) > MAX_UPLOAD_BYTES:
                status, detail = 413, f"Upload is larger than MAX_UPLOAD_BYTES={MAX_UPLOAD_BYTES}"
            else:
                status = 0
            if status:
                await JSONResponse({"detail": detail}, status_code=status)(scope, receive, send)
                return
        await self.app(scope, receive, send)


# Added before CORS, so CORS wraps it and its 411/413 answers carry the CORS headers.
app.add_middleware(UploadLimit)

# CORS: explicit allowlist from the environment. Defaults cover local
# development only; set ALLOWED_ORIGINS (comma-separated) in production.
ALLOWED_ORIGINS = env_list("ALLOWED_ORIGINS") or ["http://localhost:5173", "http://localhost:3000"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


# ============================================================
# Probes: unauthenticated so platform health checks work
# ============================================================


# The probes are async so they run on the event loop. A sync endpoint would wait for one of the
# worker threads that /predict uses, and /predict can hold a thread for up to
# INFERENCE_QUEUE_TIMEOUT_S while it waits for an inference slot; under load the probes would then
# time out and the platform would restart a healthy instance.


@app.get("/healthz", response_model=HealthResponse, tags=["probes"])
async def healthz() -> HealthResponse:
    """Liveness probe. 200 whenever the process is up, never checks the model."""
    return HealthResponse(status="ok")


@app.get(
    "/readyz",
    response_model=ReadyResponse,
    responses={503: {"model": ReadyResponse}},
    tags=["probes"],
)
async def readyz():
    """Readiness probe. 503 until the model is in memory: until the first
    /predict in lazy mode, until the background load finishes with
    WARM_START=true."""
    if not TORCH_AVAILABLE:
        detail = "model stack failed to import; see the server logs"
    elif not model_module.is_loaded():
        detail = model_module.not_ready_reason()
    else:
        return ReadyResponse(ready=True, model_loaded=True)
    # Same body shape as the 200 response, as documented in `responses`.
    return JSONResponse(
        status_code=503,
        content=ReadyResponse(ready=False, model_loaded=False, detail=detail).model_dump(),
    )


# ============================================================
# Model info
# ============================================================


@app.get(
    "/model/info",
    response_model=ModelInfoResponse,
    dependencies=[Depends(verify_api_key)],
    responses={
        401: {"model": ErrorResponse},
        429: {"description": "Rate limit exceeded"},
        503: {"model": ErrorResponse},
    },
    tags=["model"],
)
@limiter.limit(INFO_RATE_LIMIT)
def get_model_info(request: Request):
    # No docstring: it would change the OpenAPI description of this route.
    if not TORCH_AVAILABLE:
        raise HTTPException(503, _unavailable_detail())
    return ModelInfoResponse(**model_module.model_info())


# ============================================================
# Prediction
# ============================================================


def _decode(image: Image.Image) -> None:
    """Decode the pixels of an opened upload and apply its EXIF rotation, in place (400 if the
    decoder fails)."""
    try:
        image.load()
        # Phone cameras store sensor-order pixels plus an EXIF rotation tag;
        # segment the photo as viewers display it.
        ImageOps.exif_transpose(image, in_place=True)
    except Exception:  # broad on purpose: any decoder failure is a 400
        logger.warning("Could not decode uploaded image", exc_info=True)
        raise HTTPException(400, "Could not read uploaded image") from None


def _segment(image: Image.Image, include_mask: bool) -> dict:
    """model.run() for a request that holds an inference slot (500 if it fails)."""
    try:
        return model_module.run(image, include_mask=include_mask)
    except Exception:  # broad on purpose: hide the text, log the traceback
        logger.exception("Inference failed")
        raise HTTPException(500, "Inference failed; see the server logs") from None


@app.post(
    "/predict",
    response_model=PredictResponse,
    dependencies=[Depends(verify_api_key)],
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        411: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        429: {"description": "Rate limit exceeded"},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["model"],
)
@limiter.limit(PREDICT_RATE_LIMIT)
def predict(
    request: Request,
    file: UploadFile = File(..., description="Image file (PNG/JPEG/WebP...)"),
    include_mask: bool = Query(False, description="Include the per-pixel class mask as base64 PNG"),
):
    """Segment an uploaded image.

    Returns the fraction of pixels per predicted class and, optionally, the
    full class mask as a base64-encoded palettised PNG.

    The first call triggers the (lazy) model load and will be slow; watch
    /readyz to know when the model is warm.
    """
    if not TORCH_AVAILABLE:
        raise HTTPException(503, _unavailable_detail())

    try:
        image = Image.open(file.file)  # reads the header only
    except Image.DecompressionBombError:  # only if a caller re-enables Pillow's cap
        raise HTTPException(413, "Image is too large to decode") from None
    except UnidentifiedImageError:
        raise HTTPException(400, "Uploaded file is not a recognisable image") from None
    except Exception:  # broad on purpose: any decoder failure is a 400
        logger.warning("Could not open uploaded image", exc_info=True)
        raise HTTPException(400, "Could not read uploaded image") from None

    width, height = image.size
    if width * height > MAX_IMAGE_PIXELS:
        raise HTTPException(
            413,
            f"Image is {width}x{height} pixels; the limit is MAX_IMAGE_PIXELS={MAX_IMAGE_PIXELS}",
        )

    if image.mode.startswith(("I", "F")):  # 16/32-bit integer and float modes
        raise HTTPException(415, "Only 8-bit images are supported")

    try:
        model_module.get_model()  # the first call loads the model; keep it out of inference_ms
    except Exception:  # broad on purpose: logged, and the next request retries
        logger.exception("Model failed to load")
        raise HTTPException(503, "Model failed to load; see the server logs") from None

    # Decode only once an inference slot is free. A decoded upload takes 3 to 4 bytes per pixel
    # (150 to 200 MB at the default MAX_IMAGE_PIXELS), so at most MAX_CONCURRENT_INFERENCES of
    # them exist at a time; a request waiting for a slot holds its upload (spooled to a temporary
    # file) and the parsed header only.
    try:
        with model_module.inference_slot():
            try:
                _decode(image)
                result = _segment(image, include_mask)
            finally:
                image.close()  # frees the pixels before the slot goes to the next request
    except model_module.InferenceBusy:
        raise HTTPException(
            503, "All inference slots are busy; retry shortly", headers={"Retry-After": "5"}
        ) from None

    return PredictResponse(
        model_name=model_module.model_info()["model_name"],
        width=result["width"],
        height=result["height"],
        class_histogram=result["class_histogram"],
        mask_png_base64=result["mask_png_base64"],
        inference_ms=round(result["inference_ms"], 1),
    )
