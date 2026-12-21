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
- Checks before the body is read: FastAPI parses a multipart upload (and
  spools it to disk) before it resolves a route's dependencies, so the
  RequestGate middleware answers the model routes from the headers first.
  API key auth fails closed: when API_KEY is set, X-API-Key must match
  (401); when it is unset, the model routes answer 503 unless
  AUTH_DISABLED=true (local development, logged as a warning at startup).
  Then a POST /predict without Content-Length (411) or with more than
  MAX_UPLOAD_BYTES (413) is refused, and then the per-client-IP rate limit
  (429). The route dependency repeats the key check.
- CORS allowlist from ALLOWED_ORIGINS; defaults to localhost dev ports, not
  "*".
- Observability without extra dependencies: an X-Request-ID on every
  response, one JSON log line per request, and /metrics in the Prometheus
  text format, unauthenticated like the probes (counts and timings only).
"""

import bisect
import json
import logging
import math
import os
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.security import APIKeyHeader
from limits import parse_many
from PIL import Image, ImageOps, UnidentifiedImageError
from slowapi import Limiter
from slowapi.util import get_remote_address
from starlette.routing import Match
from starlette.types import ASGIApp, Message, Receive, Scope, Send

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
# The routes RequestGate (below) checks before the body is read, with their per-client-IP rate
# limits. Parsed here, so a malformed limit string stops startup instead of failing per request.
RATE_LIMITS = {
    ("POST", "/predict"): parse_many(PREDICT_RATE_LIMIT),
    ("GET", "/model/info"): parse_many(INFO_RATE_LIMIT),
}

# Decoding is bounded separately from inference: MAX_IMAGE_SIDE only applies
# after the full-resolution image is in memory (about 3 bytes per pixel).
MAX_IMAGE_PIXELS = env_int("MAX_IMAGE_PIXELS", 50_000_000)
# Switch off Pillow's fixed decompression-bomb cap (~179 Mpx): the check below
# uses the same header size, so MAX_IMAGE_PIXELS is the only limit and its
# message is the one clients see.
Image.MAX_IMAGE_PIXELS = None
# Request body limit for /predict, checked from Content-Length before the body is read.
MAX_UPLOAD_BYTES = env_int("MAX_UPLOAD_BYTES", 50_000_000)
env_bool("AUTH_DISABLED")  # read per request (auth_failure); parsed here so a typo stops startup

# slowapi's Limiter keeps the request counts (in process memory, fixed windows); RequestGate
# checks them.
limiter = Limiter(key_func=get_remote_address)

# ============================================================
# API key authentication (fails closed unless AUTH_DISABLED=true)
# ============================================================

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def auth_failure(api_key: str | None) -> tuple[int, str] | None:
    """(status, detail) if a request with this X-API-Key value must be refused, else None.

    With API_KEY set, the header must match it. Without API_KEY the answer is 503 (the server is
    not configured) unless AUTH_DISABLED is true, so a deployment that lost its secret does not
    serve unauthenticated. The env vars are read per request, which keeps the check testable.
    The comparison is constant-time so response timing does not reveal how much of a guessed
    key was right.
    """
    configured = os.environ.get("API_KEY", "")
    if not configured:
        if env_bool("AUTH_DISABLED"):
            return None  # local development: auth switched off explicitly
        return 503, "Authentication is not configured: set API_KEY, or AUTH_DISABLED=true locally"
    if not secrets.compare_digest((api_key or "").encode(), configured.encode()):
        return 401, "Invalid or missing API key"
    return None


async def verify_api_key(api_key: str | None = Depends(_api_key_header)) -> None:
    """The model routes' dependency: the same check as RequestGate, which has already refused
    the request before its body was read. This one runs after FastAPI has parsed the body; it
    stays as a second line in case the middleware is removed, and it puts the X-API-Key scheme
    in the OpenAPI schema."""
    failure = auth_failure(api_key)
    if failure:
        raise HTTPException(*failure)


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


def _header(scope: Scope, name: bytes) -> bytes | None:
    """First value of a request header; ASGI servers lower-case the names."""
    return next((value for key, value in scope["headers"] if key == name), None)


def _upload_size_failure(length: bytes | None) -> tuple[int, str] | None:
    if length is None:
        return 411, "Content-Length is required"
    if not length.isdigit():
        return 400, "Invalid Content-Length"
    if int(length) > MAX_UPLOAD_BYTES:
        return 413, f"Upload is larger than MAX_UPLOAD_BYTES={MAX_UPLOAD_BYTES}"
    return None


def _rate_limit_failure(scope: Scope, route: tuple[str, str]) -> tuple[int, str, dict] | None:
    """Counts the request against its client IP's limits; (429, detail, headers) once over."""
    client = get_remote_address(Request(scope))
    for item in RATE_LIMITS[route]:
        if not limiter.limiter.hit(item, client, *route):
            reset_at = limiter.limiter.get_window_stats(item, client, *route).reset_time
            retry_after = max(1, math.ceil(reset_at - time.time()))
            return 429, f"Rate limit exceeded: {item}", {"Retry-After": str(retry_after)}
    return None


class RequestGate:
    """Answers POST /predict and GET /model/info from the request line and headers alone,
    before any of the body is read. FastAPI parses a multipart form (and spools the upload to
    a temporary file) before it resolves the route's dependencies, so checks made there would
    come after the upload. In order:

    1. API key (auth_failure): 503 when auth is not configured, 401 for a missing or wrong key.
    2. POST /predict only: 411 without a Content-Length (a chunked upload has none), 400 for a
       malformed one, 413 above MAX_UPLOAD_BYTES. The ASGI server delivers at most
       Content-Length bytes of body, so the header bounds what the multipart parser can spool.
    3. Rate limit per client IP: 429 with Retry-After. Requests refused by 1 or 2 are not
       counted; every other request is, whatever its outcome.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        refusal = _refusal(scope) if scope["type"] == "http" else None
        if refusal:
            status, detail, headers = refusal
            response = JSONResponse({"detail": detail}, status_code=status, headers=headers)
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def _refusal(scope: Scope) -> tuple[int, str, dict | None] | None:
    route = (scope["method"], route_path(scope))
    if route not in RATE_LIMITS:
        return None  # not a model route: the probes and the docs need no key
    api_key = _header(scope, b"x-api-key")
    failure = auth_failure(api_key.decode("latin-1") if api_key is not None else None)
    if not failure and route == ("POST", "/predict"):
        failure = _upload_size_failure(_header(scope, b"content-length"))
    if failure:
        return *failure, None
    return _rate_limit_failure(scope, route)


# Added before CORS, so CORS wraps it and its answers carry the CORS headers.
app.add_middleware(RequestGate)

# CORS: explicit allowlist from the environment. Defaults cover local
# development only; set ALLOWED_ORIGINS (comma-separated) in production.
ALLOWED_ORIGINS = env_list("ALLOWED_ORIGINS") or ["http://localhost:5173", "http://localhost:3000"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
)


# ============================================================
# Observability: request IDs, one log line per request, metrics
# ============================================================

request_logger = logging.getLogger("cv-inference.requests")

# An incoming X-Request-ID is kept if it looks like an ID; anything else is replaced.
_REQUEST_ID = re.compile(rb"[A-Za-z0-9._-]{1,128}")
# Label values are bounded: route templates, these methods (others count as OTHER), statuses.
_METHODS = {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}
LATENCY_BUCKETS_S = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)


class Metrics:
    """Request counts by route, method and status, and a latency histogram by route, for this
    process since it started. Updated by the middleware and read by /metrics, both on the event
    loop, so no lock is needed."""

    def __init__(self) -> None:
        self.counts: dict[tuple[str, str, int], int] = {}
        self.buckets: dict[str, list[int]] = {}  # per route: one count per bucket, then +Inf
        self.sums: dict[str, float] = {}

    def observe(self, route: str, method: str, status: int, seconds: float) -> None:
        key = (route, method if method in _METHODS else "OTHER", status)
        self.counts[key] = self.counts.get(key, 0) + 1
        buckets = self.buckets.setdefault(route, [0] * (len(LATENCY_BUCKETS_S) + 1))
        buckets[bisect.bisect_left(LATENCY_BUCKETS_S, seconds)] += 1  # first bucket with le >= s
        self.sums[route] = self.sums.get(route, 0.0) + seconds

    def render(self) -> str:
        """Prometheus text exposition format, version 0.0.4."""
        lines = [
            "# HELP http_requests_total Requests answered, by route, method and status.",
            "# TYPE http_requests_total counter",
        ]
        for (route, method, status), count in sorted(self.counts.items()):
            labels = f'route="{route}",method="{method}",status="{status}"'
            lines.append(f"http_requests_total{{{labels}}} {count}")
        lines += [
            "# HELP http_request_duration_seconds Time to answer a request, by route.",
            "# TYPE http_request_duration_seconds histogram",
        ]
        name = "http_request_duration_seconds"
        for route, buckets in sorted(self.buckets.items()):
            cumulative = 0
            for le, count in zip([*map(str, LATENCY_BUCKETS_S), "+Inf"], buckets, strict=True):
                cumulative += count
                lines.append(f'{name}_bucket{{route="{route}",le="{le}"}} {cumulative}')
            lines.append(f'{name}_sum{{route="{route}"}} {self.sums[route]}')
            lines.append(f'{name}_count{{route="{route}"}} {cumulative}')
        return "\n".join(lines) + "\n"


metrics = Metrics()


def _route_label(scope: Scope) -> str:
    """The path template of the route a request matches (whatever its method), or "unmatched",
    so that unknown paths do not each get their own label."""
    for route in app.routes:
        if route.matches(scope)[0] != Match.NONE:
            return getattr(route, "path", "unmatched")
    return "unmatched"


class RequestObservability:
    """The outermost of the app's middleware. Gives every request an ID (a sane incoming
    X-Request-ID, else a new one) and returns it in the X-Request-ID response header; when the
    response is done, logs one JSON line (request ID, method, route, status, duration) and
    records the request in `metrics`. Requests refused by RequestGate are included."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        start = time.perf_counter()
        incoming = _header(scope, b"x-request-id")
        if incoming is not None and _REQUEST_ID.fullmatch(incoming):
            request_id = incoming.decode("ascii")
        else:
            request_id = uuid.uuid4().hex
        route = _route_label(scope)
        status = 0  # until the response starts

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = [*message.get("headers", []), (b"x-request-id", request_id.encode())]
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            # Answer an unhandled error here, so that its 500 carries the ID too. Starlette's
            # error middleware outside then sends nothing more and re-raises for the server log
            # (a handler registered for Exception would no longer get to answer).
            if not status:
                error = PlainTextResponse("Internal Server Error", status_code=500)
                await error(scope, receive, send_with_id)
            raise
        finally:
            status = status or 500
            seconds = time.perf_counter() - start
            metrics.observe(route, scope["method"], status, seconds)
            line = {
                "request_id": request_id,
                "method": scope["method"],
                "route": route,
                "status": status,
                "duration_ms": round(seconds * 1000, 1),
            }
            request_logger.info(json.dumps(line))


# Added last, so it is the outermost: it sees the answers of CORS and RequestGate too.
app.add_middleware(RequestObservability)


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


@app.get("/metrics", response_class=PlainTextResponse, tags=["probes"])
async def get_metrics() -> PlainTextResponse:
    """Prometheus metrics of this process: requests by route, method and status, and a latency
    histogram by route. Unauthenticated, like the probes: it holds only counts and timings."""
    return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")


# ============================================================
# Model info
# ============================================================


@app.get(
    "/model/info",
    response_model=ModelInfoResponse,
    dependencies=[Depends(verify_api_key)],
    responses={
        401: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["model"],
)
def get_model_info():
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
        429: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["model"],
)
def predict(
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
