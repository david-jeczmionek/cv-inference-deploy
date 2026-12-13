# cv-inference-deploy

A template for serving a PyTorch computer-vision model over HTTP with FastAPI
and Docker. It covers the parts every such service needs: lazy model loading,
separate liveness/readiness probes, optional API-key auth, rate limiting, a
CORS allowlist, a clean 503 when torch is missing, and CPU and GPU images.

The bundled demo serves torchvision's pretrained `deeplabv3_resnet50` semantic
segmentation model: 21 classes (background plus the 20 Pascal VOC
categories), trained by torchvision on the subset of COCO that contains those
categories. Serving another torchvision segmentation model or your own
fine-tuned checkpoint is configuration only; a different architecture means
editing `app/model.py`, plus `app/schemas.py` and the predict tests if the
response shape changes (see [Swap in your own model](#swap-in-your-own-model)).

The test suite (36 tests) runs on CPU without downloading anything: the
predict tests inject a dummy model into the lazy singleton, and the
checkpoint tests build a small torchvision model with random weights. The
pretrained-weight download path is not exercised by the tests or CI.

## Architecture

```
                        ┌──────────────────────────────────────────────┐
                        │                 Container                    │
                        │                                              │
  client ──POST /predict──▶  FastAPI (app/main.py)                     │
    │       X-API-Key    │    │  CORS ─ auth ─ rate limit              │
    │                    │    ▼                                        │
    │                    │  app/model.py                               │
    │                    │    lazy singleton ──▶ torch model (eval)    │
    │                    │    (loads on first        │                 │
    │                    │     request)              ▼                 │
    │◀── class histogram ─── postprocess ◀── segmentation logits       │
    │      + mask PNG    │                                             │
    │                    │                                             │
  platform ─GET /healthz─▶  liveness  (always 200 while process is up) │
  probes   ─GET /readyz──▶  readiness (503 until model is loaded)      │
                        └──────────────────────────────────────────────┘
```

## Quickstart

```bash
cp .env.example .env        # optional; every entry in it is empty or commented out
docker compose up --build
```

The API answers `/healthz` a few seconds after the container starts (the
torch import); the pretrained weights (about 160 MB) are downloaded and
loaded on the first prediction request. Replace `sample.jpg` below with any
photo.

```bash
# Liveness
curl http://localhost:8080/healthz

# Readiness (503 until first predict, or set WARM_START=true)
curl http://localhost:8080/readyz

# Predict — first call triggers the model load, so it takes a while
curl -X POST "http://localhost:8080/predict" \
  -F "file=@sample.jpg"

# Predict with the segmentation mask included as base64 PNG
curl -X POST "http://localhost:8080/predict?include_mask=true" \
  -F "file=@sample.jpg"

# With auth enabled (API_KEY set in .env): load .env into this shell first
set -a; . ./.env; set +a
curl -X POST "http://localhost:8080/predict" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@sample.jpg"
```

Response format (the values are illustrative, not from a recorded run):

```json
{
  "model_name": "deeplabv3_resnet50",
  "width": 1024,
  "height": 683,
  "class_histogram": { "background": 0.8312, "dog": 0.1471, "person": 0.0217 },
  "mask_png_base64": null,
  "inference_ms": 842.3
}
```

Interactive API docs: http://localhost:8080/docs

### Local development (no Docker)

Needs Python 3.11 (the version CI and the CPU Docker image use). The pinned
torch 2.4.1 and numpy 1.26 have no wheels for Python 3.13 or newer.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt      # runtime deps + pytest/httpx
pytest                                   # no weight download
uvicorn app.main:app --reload --port 8080
```

On Linux x86_64, PyPI's torch is the CUDA build (several GB). CI
(`.github/workflows/ci.yml`) avoids that by installing the CPU wheels first:
`pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu`.

## Features

- **Lazy model loading**: the model is a thread-safe lazy singleton that
  loads on the first request, not at startup, so the container binds its port
  quickly, startup probes pass, and the memory spike of loading happens after
  the platform can observe the container. `WARM_START=true` starts the load
  in a background thread at startup; the port still opens immediately.
- **Liveness/readiness split**: `/healthz` is always 200 while the process is
  up; `/readyz` returns 503 (same JSON shape, reason in `detail`) until the
  model is in memory. Point startup and liveness probes at `/healthz`. Gate
  traffic on `/readyz` only with `WARM_START=true`: in the default lazy mode
  the model loads on the first `/predict`, so an instance held back until
  `/readyz` is 200 would never receive that request. In lazy mode, use
  `/readyz` for monitoring. A failed warm load is retried only by the next
  `/predict`, so a readiness-gated instance then stays out of rotation until
  it is replaced.
- **Missing torch**: the model stack is imported in a try/except behind
  `TORCH_AVAILABLE`. If torch/torchvision cannot be imported (`ImportError`,
  or `OSError` from a native library), the service still starts and the
  model endpoints return 503 with the import error instead of crash-looping. A malformed setting (e.g. `MAX_IMAGE_SIDE=abc`) stops
  startup with an error instead.
- **API-key auth with dev passthrough**: `X-API-Key` header, enforced only
  when the `API_KEY` env var is set (constant-time comparison). Unset means
  local dev mode, no auth; a warning is logged at startup.
- **Rate limiting**: slowapi; by default `/predict` 10/minute and
  `/model/info` 60/minute per client IP. The limits apply after the API-key
  check, so requests rejected with 401 are not counted (see Limitations).
- **Upload bound**: images with more than `MAX_IMAGE_PIXELS` pixels are
  rejected with 413 from the header, before decoding; `MAX_IMAGE_SIDE` then
  bounds the size used for inference.
- **CORS allowlist from env**: `ALLOWED_ORIGINS` comma-separated; defaults to
  localhost dev ports, not `*`.
- **CPU + GPU images**: `Dockerfile` (python-slim, non-root) and
  `Dockerfile.gpu` (official PyTorch CUDA runtime base).
- **Checkpoint formats**: `load_weights()` handles PyTorch Lightning `.ckpt`
  files (state dict nested under `"state_dict"`, `model.` prefixes stripped)
  and `.pth` files (raw, or nested under `"state_dict"` or `"model"`), and
  drops auxiliary-head tensors (`aux_classifier.*`) that the inference model
  does not have. Tests cover each layout on a toy model, and a fine-tuned-style
  `deeplabv3_mobilenet_v3_large` checkpoint with an aux head and 3 classes
  served end to end through `/predict`.

## Deployment

- [Google Cloud Run](docs/deploy-gcp.md): build with Cloud Build, sizing
  flags, min-instances trade-offs, why lazy loading matters for cold starts.
- [AWS ECS Fargate + ECR](docs/deploy-aws.md): task definition, ALB health
  check gotchas, secrets, GPU options.

These guides are written from the platforms' documentation; the template has
not been deployed to either platform as part of this repo, and the sizing
figures in them are estimates.

## Swap in your own model

`app/model.py` is the extension point for code changes.

1. **Different torchvision model**: set `MODEL_NAME` to any
   `torchvision.models.segmentation` factory (`fcn_resnet50`,
   `lraspp_mobilenet_v3_large`, ...). No code changes.
2. **Your own fine-tuned torchvision weights**: set `WEIGHTS_PATH` to a
   `.ckpt` or `.pth` file (mount it into the container) trained on the
   architecture named by `MODEL_NAME`. Set `NUM_CLASSES` to the checkpoint's
   class count (default 21) and, optionally, `CLASS_NAMES` (comma-separated)
   for the labels the API reports; without `CLASS_NAMES`, 21 classes are
   reported with the VOC names and other counts as `"0"`, `"1"`, ...
   Auxiliary-head tensors from training are ignored. No code changes.
3. **A different architecture entirely**: replace the factory call inside
   `get_model()` with your own model class, and adjust `predict()` /
   `_preprocess()` for your input pipeline and output head (classification,
   detection, ...). Set `CLASS_NAMES` (or edit `VOC_CLASSES`) for your label
   set, and update `app/schemas.py` if the response shape changes. Probes,
   auth, rate limits and the Docker files carry over unchanged; the predict
   tests need a dummy model with your output format.

## Configuration

All settings are optional; an empty value means the default, and a malformed
value stops startup with an error.

| Variable              | Default                | Purpose                                              |
| --------------------- | ---------------------- | ---------------------------------------------------- |
| `API_KEY`             | *(empty = auth off)*   | Required value of the `X-API-Key` header             |
| `ALLOWED_ORIGINS`     | localhost dev ports    | Comma-separated CORS allowlist                       |
| `MODEL_NAME`          | `deeplabv3_resnet50`   | torchvision segmentation factory name                |
| `WEIGHTS_PATH`        | *(empty = pretrained)* | Path to custom `.ckpt`/`.pth` weights                |
| `NUM_CLASSES`         | `21`                   | Output classes of the custom checkpoint              |
| `CLASS_NAMES`         | VOC names for 21       | Comma-separated labels reported by the API           |
| `WARM_START`          | *(empty = lazy)*       | `true` to start loading the model at startup         |
| `MAX_IMAGE_SIDE`      | `1024`                 | Longest side (px) used for inference                 |
| `MAX_IMAGE_PIXELS`    | `50000000`             | Larger uploads are rejected with 413 before decoding |
| `PREDICT_RATE_LIMIT`  | `10/minute`            | Per-client-IP limit on `/predict`                    |
| `INFO_RATE_LIMIT`     | `60/minute`            | Per-client-IP limit on `/model/info`                 |
| `FORWARDED_ALLOW_IPS` | `127.0.0.1`            | Proxies whose `X-Forwarded-For` uvicorn trusts       |

## Repo layout

```
app/main.py           FastAPI app: probes, auth, rate limits, CORS, /predict
app/model.py          lazy model singleton, weight loading, pre/post-processing
app/config.py         environment-variable parsing
app/schemas.py        pydantic response models
tests/test_api.py     API, config and checkpoint tests (CPU, no downloads)
docs/                 Cloud Run and ECS Fargate deployment notes
Dockerfile            CPU image (python:3.11-slim, non-root)
Dockerfile.gpu        GPU image (pytorch/pytorch CUDA runtime base)
requirements.txt      pinned runtime dependencies (installed in the images)
requirements-dev.txt  runtime + test dependencies
```

## Limitations

- The rate limiter keeps counts in process memory and keys on the client IP.
  Each instance counts separately, and behind a load balancer uvicorn only
  trusts `X-Forwarded-For` from 127.0.0.1 by default, so all clients share one
  bucket unless you set `FORWARDED_ALLOW_IPS` (or `--forwarded-allow-ips`) to
  the proxy's addresses. uvicorn 0.24 accepts exact IPs or `*`; with `*` it
  uses the first `X-Forwarded-For` entry, which a client can set itself.
  Requests rejected with 401 are not counted, so the app does not throttle
  key guessing. Treat these limits as best-effort and enforce hard limits at
  the load balancer, WAF or API gateway.
- There is no request-body size limit in the app: the upload is received in
  full (spooled to a temporary file) before the pixel check runs. Cap the
  request size at the proxy.
- `Dockerfile` installs torch from PyPI, which on linux/amd64 pulls the CUDA
  build (plus nvidia-* wheels) and makes the CPU image several GB; arm64
  builds (e.g. a native build on Apple Silicon) get the CPU-only wheel.
  Install from `https://download.pytorch.org/whl/cpu` for a small amd64
  image.
- One image per request, no batching or request queue; inference runs in
  FastAPI's thread pool.
- Preprocessing scales the longest side down to `MAX_IMAGE_SIDE` (1024 px by
  default). torchvision evaluates these weights after resizing the shorter
  side to 520 px, so accuracy here can differ from torchvision's published
  figures; segmentation accuracy is not measured in this repo.
- `load_weights` calls `torch.load` with the default `weights_only`, which is
  `False` in the pinned torch 2.4.1: a checkpoint can run arbitrary code when
  unpickled, so only load files you trust (torch 2.6 and later default to
  `weights_only=True`).

## Third-party models, data and licences

- **torchvision** (BSD-3-Clause) provides the model code and the pretrained
  weights. The default weights, `DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1`
  (https://download.pytorch.org/models/deeplabv3_resnet50_coco-cd0a2569.pth,
  about 160 MB), are downloaded at runtime into the torch cache and are not
  redistributed by this repo. torchvision notes that pretrained weights can
  carry licences or terms derived from their training data; check them for
  your use case.
- **Training data of the default weights**: a subset of COCO restricted to
  the 20 Pascal VOC categories. COCO annotations are CC BY 4.0; the images
  are subject to the Flickr Terms of Use.
- References:
  - Chen, L.-C., Papandreou, G., Schroff, F., Adam, H. (2017). Rethinking
    Atrous Convolution for Semantic Image Segmentation. arXiv:1706.05587.
  - Lin, T.-Y. et al. (2014). Microsoft COCO: Common Objects in Context.
    ECCV 2014.
  - Everingham, M. et al. (2010). The Pascal Visual Object Classes (VOC)
    Challenge. International Journal of Computer Vision 88(2), 303–338.

## License

MIT, see [LICENSE](LICENSE).
