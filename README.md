# cv-inference-deploy

A template for serving a PyTorch computer-vision model over HTTP with FastAPI
and Docker. It covers the parts every such service needs: lazy model loading,
separate liveness/readiness probes, optional API-key auth, rate limiting, a
CORS allowlist, a clean 503 when torch is missing, and CPU and GPU images.

The bundled demo serves torchvision's pretrained `deeplabv3_resnet50` semantic
segmentation model (21 Pascal VOC classes). Swapping in another model means
editing one file (see [Swap in your own model](#swap-in-your-own-model)).

The test suite (16 tests) runs in a few seconds on CPU with a dummy model
injected into the lazy singleton, so it needs no weight download. The real
pretrained-model path is not exercised by the tests or CI.

## Architecture

```
                        ┌──────────────────────────────────────────────┐
                        │                 Container                    │
                        │                                              │
  client ──POST /predict──▶  FastAPI (app/main.py)                     │
    │       X-API-Key    │    │  auth ─ rate limit ─ CORS              │
    │                    │    ▼                                        │
    │                    │  app/model.py                               │
    │                    │    lazy singleton ──▶ torch model (eval)    │
    │                    │    (loads on first        │                 │
    │                    │     request)              ▼                 │
    │◀── class histogram ─── postprocess ◀── segmentation logits       │
    │      + mask PNG    │                                              │
    │                    │                                              │
  platform ─GET /healthz─▶  liveness  (always 200 while process is up) │
  probes   ─GET /readyz──▶  readiness (503 until model is loaded)      │
                        └──────────────────────────────────────────────┘
```

## Quickstart

```bash
cp .env.example .env        # optional; defaults work without it
docker compose up --build
```

The API answers `/healthz` as soon as uvicorn starts; the pretrained weights
(about 160 MB) are downloaded and loaded on the first prediction request.
Replace `sample.jpg` below with any photo.

```bash
# Liveness (immediate)
curl http://localhost:8080/healthz

# Readiness (503 until first predict, or set WARM_START=true)
curl http://localhost:8080/readyz

# Predict — first call triggers the model load, so it takes a while
curl -X POST "http://localhost:8080/predict" \
  -F "file=@sample.jpg"

# Predict with the segmentation mask included as base64 PNG
curl -X POST "http://localhost:8080/predict?include_mask=true" \
  -F "file=@sample.jpg"

# With auth enabled (API_KEY set in .env)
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

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                                   # dummy model, no weight download
uvicorn app.main:app --reload --port 8080
```

CI (`.github/workflows/ci.yml`) installs the CPU builds of torch/torchvision
and runs `pytest` on Ubuntu with Python 3.11.

## Features

- **Lazy model loading**: the model is a thread-safe lazy singleton that
  loads on the first request, not at startup, so the container binds its port
  quickly, startup probes pass, and the memory spike of loading happens after
  the platform can observe the container. `WARM_START=true` loads eagerly.
- **Liveness/readiness split**: `/healthz` is always 200 while the process is
  up; `/readyz` returns 503 (same JSON shape) until the model is in memory.
  Point platform liveness at the former, traffic gating at the latter.
- **Missing torch**: the model stack is imported in a try/except behind
  `TORCH_AVAILABLE`. Without torch the service still starts and `/predict`
  returns a 503 with the reason instead of crash-looping.
- **API-key auth with dev passthrough**: `X-API-Key` header, enforced only
  when the `API_KEY` env var is set. Unset means local dev mode, no auth.
- **Rate limiting**: slowapi; `/predict` 10/minute and `/model/info`
  60/minute per client IP (see Limitations).
- **CORS allowlist from env**: `ALLOWED_ORIGINS` comma-separated; defaults to
  localhost dev ports, never `*`.
- **CPU + GPU images**: `Dockerfile` (python-slim, non-root) and
  `Dockerfile.gpu` (official PyTorch CUDA runtime base).
- **Checkpoint formats**: `load_weights()` handles PyTorch Lightning `.ckpt`
  files (state dict nested under `"state_dict"`, `model.` prefixes stripped)
  and raw or wrapped `.pth` state dicts; both are covered by tests.

## Deployment

- [Google Cloud Run](docs/deploy-gcp.md): build with Cloud Build, sizing
  flags, min-instances trade-offs, why lazy loading matters for cold starts.
- [AWS ECS Fargate + ECR](docs/deploy-aws.md): task definition, ALB health
  check gotchas, secrets, GPU options.

These guides are written from the platforms' documentation; the template has
not been deployed to either platform as part of this repo, and the sizing
figures in them are estimates.

## Swap in your own model

`app/model.py` is the single extension point.

1. **Different torchvision model** — set `MODEL_NAME` to any
   `torchvision.models.segmentation` factory (`fcn_resnet50`,
   `lraspp_mobilenet_v3_large`, ...). No code changes.
2. **Your own fine-tuned weights** — set `WEIGHTS_PATH` to a `.ckpt` or `.pth`
   file (mount it into the container). `load_weights()` normalises both
   formats onto the architecture selected by `MODEL_NAME`.
3. **A different architecture entirely** — replace the factory call inside
   `get_model()` with your own model class, and adjust `predict()` /
   `_preprocess()` for your input pipeline and output head (classification,
   detection, ...). Update `VOC_CLASSES` to your label set and
   `app/schemas.py` if the response shape changes. Probes, auth, rate limits
   and the Docker files carry over unchanged; the predict tests need a dummy
   model with your output format.

## Configuration

| Variable          | Default               | Purpose                                        |
| ----------------- | --------------------- | ---------------------------------------------- |
| `API_KEY`         | *(empty = auth off)*  | Required value of the `X-API-Key` header       |
| `ALLOWED_ORIGINS` | localhost dev ports   | Comma-separated CORS allowlist                 |
| `MODEL_NAME`      | `deeplabv3_resnet50`  | torchvision segmentation factory name          |
| `WEIGHTS_PATH`    | *(empty = pretrained)*| Path to custom `.ckpt`/`.pth` weights          |
| `WARM_START`      | *(empty = lazy)*      | `true` to load the model at startup            |
| `MAX_IMAGE_SIDE`  | `1024`                | Downscale bound for uploaded images (px)       |

## Repo layout

```
app/main.py         FastAPI app: probes, auth, rate limits, CORS, /predict
app/model.py        lazy model singleton, weight loading, pre/post-processing
app/schemas.py      pydantic response models
tests/test_api.py   API and checkpoint tests (dummy model, CPU)
docs/               Cloud Run and ECS Fargate deployment notes
Dockerfile          CPU image (python:3.12-slim, non-root)
Dockerfile.gpu      GPU image (pytorch/pytorch CUDA runtime base)
```

## Limitations

- The rate limiter keeps counts in process memory and keys on the client IP.
  Each instance counts separately, and behind a load balancer uvicorn only
  trusts `X-Forwarded-For` from 127.0.0.1 by default, so all clients share one
  bucket unless you set `--forwarded-allow-ips` to the proxy's address.
- `Dockerfile` installs torch from PyPI, which on Linux pulls the CUDA build
  and makes the CPU image several GB. Install from
  `https://download.pytorch.org/whl/cpu` for a smaller image.
- One image per request, no batching or request queue; inference runs in
  FastAPI's thread pool.
- `load_weights` calls `torch.load` with the default `weights_only`, which is
  `False` in the pinned torch 2.4.1: a checkpoint can run arbitrary code when
  unpickled, so only load files you trust (torch 2.6 and later default to
  `weights_only=True`).

## License

MIT, see [LICENSE](LICENSE).
