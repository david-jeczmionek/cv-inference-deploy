"""FastAPI application: health/readiness probes, authenticated + rate-limited
image segmentation endpoint, graceful degradation when optional capabilities
are missing.

Design notes
------------
- Graceful degradation: heavy/optional imports are wrapped in try/except and
  gated behind *_AVAILABLE flags. The app always starts; endpoints that need
  a missing capability return 503 with an actionable message instead of the
  whole service crash-looping.
- Liveness vs readiness split: /healthz says "process is up" (always 200),
  /readyz says "model is loaded, send traffic" (503 until then). Point your
  platform's startup/liveness probe at /healthz and readiness probe at
  /readyz so lazy model loading doesn't get the container killed.
- API key auth with dev passthrough: when API_KEY is unset, auth is
  disabled (local development); when set, X-API-Key must match.
- CORS allowlist from the environment, never "*".
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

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
# Graceful degradation: optional capabilities
# ============================================================

TORCH_AVAILABLE = False
try:
    from app import model as model_module
    TORCH_AVAILABLE = True
except Exception as e:  # noqa: BLE001 — any import failure means "not available"
    model_module = None
    logging.warning("PyTorch/model stack not available: %s", e)

PIL_AVAILABLE = False
try:
    from PIL import Image, UnidentifiedImageError
    PIL_AVAILABLE = True
except Exception as e:  # noqa: BLE001
    logging.warning("Pillow not available: %s", e)

# ============================================================
# Rate limiting
# ============================================================

limiter = Limiter(key_func=get_remote_address)

# ============================================================
# API key authentication (dev passthrough when API_KEY unset)
# ============================================================

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: Optional[str] = Depends(_api_key_header)):
    """Enforce X-API-Key when API_KEY is configured; allow all otherwise.

    Reading the env var per-request (rather than at import time) keeps the
    dependency testable and lets the key be rotated without code changes.
    """
    configured = os.environ.get("API_KEY", "")
    if not configured:
        return  # dev mode: no key configured, allow all
    if api_key != configured:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# ============================================================
# App + middleware
# ============================================================

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Optionally warm-start the model (WARM_START=true). Default is lazy."""
    if TORCH_AVAILABLE:
        try:
            model_module.warm_start_if_requested()
        except Exception as e:  # noqa: BLE001 — warm start is best-effort
            logger.warning("Warm start failed (model will lazy-load): %s", e)
    yield


app = FastAPI(
    title="CV Inference API",
    description="Template service for serving PyTorch computer-vision models",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS: explicit allowlist from the environment. Defaults cover local
# development only — set ALLOWED_ORIGINS (comma-separated) in production.
ALLOWED_ORIGINS = (
    os.environ.get("ALLOWED_ORIGINS", "").split(",")
    if os.environ.get("ALLOWED_ORIGINS")
    else ["http://localhost:5173", "http://localhost:3000"]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


# ============================================================
# Probes — unauthenticated so platform health checks work
# ============================================================

@app.get("/healthz", response_model=HealthResponse, tags=["probes"])
def healthz():
    """Liveness probe. 200 whenever the process is up — never checks the model."""
    return HealthResponse(status="ok")


@app.get(
    "/readyz",
    response_model=ReadyResponse,
    responses={503: {"model": ReadyResponse}},
    tags=["probes"],
)
def readyz():
    """Readiness probe. 503 until the model is loaded (lazy load means this
    stays 503 until the first /predict, unless WARM_START=true)."""
    loaded = TORCH_AVAILABLE and model_module.is_loaded()
    if not loaded:
        detail = (
            "model not loaded yet" if TORCH_AVAILABLE
            else "torch not installed — inference unavailable"
        )
        # Same body shape as the 200 response, as documented in `responses`.
        return JSONResponse(
            status_code=503,
            content=ReadyResponse(ready=False, model_loaded=False, detail=detail).model_dump(),
        )
    return ReadyResponse(ready=True, model_loaded=True)


# ============================================================
# Model info
# ============================================================

@app.get(
    "/model/info",
    response_model=ModelInfoResponse,
    dependencies=[Depends(verify_api_key)],
    responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["model"],
)
@limiter.limit("60/minute")
def get_model_info(request: Request):
    if not TORCH_AVAILABLE:
        raise HTTPException(503, "torch not installed — model info unavailable")
    return ModelInfoResponse(**model_module.model_info())


# ============================================================
# Prediction
# ============================================================

@app.post(
    "/predict",
    response_model=PredictResponse,
    dependencies=[Depends(verify_api_key)],
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["model"],
)
@limiter.limit("10/minute")
def predict(
    request: Request,
    file: UploadFile = File(..., description="Image file (PNG/JPEG/WebP...)"),
    include_mask: bool = Query(
        False, description="Include the per-pixel class mask as base64 PNG"),
):
    """Segment an uploaded image.

    Returns the fraction of pixels per predicted class and, optionally, the
    full class mask as a base64-encoded palettised PNG.

    The first call triggers the (lazy) model load and will be slow; watch
    /readyz to know when the model is warm.
    """
    if not TORCH_AVAILABLE:
        raise HTTPException(
            503, "Inference unavailable: torch is not installed in this image")
    if not PIL_AVAILABLE:
        raise HTTPException(503, "Inference unavailable: Pillow is not installed")

    try:
        image = Image.open(file.file)
        image.load()
    except UnidentifiedImageError:
        raise HTTPException(400, "Uploaded file is not a recognisable image")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Could not read uploaded image: {e}")

    try:
        start = time.perf_counter()
        result = model_module.predict(image, include_mask=include_mask)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
    except Exception as e:  # noqa: BLE001
        logger.exception("Inference failed")
        raise HTTPException(500, f"Inference failed: {e}")

    return PredictResponse(
        model_name=model_module.model_info()["model_name"],
        width=result["width"],
        height=result["height"],
        class_histogram=result["class_histogram"],
        mask_png_base64=result["mask_png_base64"],
        inference_ms=round(elapsed_ms, 1),
    )
