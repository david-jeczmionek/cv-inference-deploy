# cv-inference-deploy

A batteries-included template for serving PyTorch computer-vision models over
HTTP. FastAPI + Docker, with the production details already handled: lazy model
loading, health/readiness probes, API-key auth, rate limiting, CORS, graceful
degradation, and both CPU and GPU images.

The bundled demo serves torchvision's pretrained `deeplabv3_resnet50` semantic
segmentation model — swap in your own model by editing one file
(see [Swap in your own model](#swap-in-your-own-model)).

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
cp .env.example .env        # optional — defaults work out of the box
docker compose up --build
```

The API is up within seconds; the model downloads/loads on the first
prediction request.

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

Example response:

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
uvicorn app.main:app --reload --port 8080
pytest        # fast — tests inject a dummy model, no weight download
```

## Features

- **Lazy model loading** — the model is a thread-safe lazy singleton that
  loads on the first request, not at startup. Containers bind the port in
  seconds, platform startup probes pass, and memory spikes happen where they
  are observable. Opt into eager loading with `WARM_START=true`.
- **Liveness/readiness split** — `/healthz` is always 200 while the process is
  up; `/readyz` returns 503 until the model is in memory. Point platform
  liveness at the former, traffic-gating at the latter.
- **Graceful degradation** — optional capabilities are probed with try/except
  imports behind `*_AVAILABLE` flags. If torch is missing, the service still
  starts and `/predict` returns an actionable 503 instead of crash-looping.
- **API-key auth with dev passthrough** — `X-API-Key` header, enforced only
  when the `API_KEY` env var is set. Unset = local dev mode, no auth.
- **Rate limiting** — slowapi; `/predict` limited to 10/minute per client IP.
- **CORS allowlist from env** — `ALLOWED_ORIGINS` comma-separated; defaults to
  localhost dev ports, never `*`.
- **CPU + GPU images** — `Dockerfile` (python-slim, non-root) and
  `Dockerfile.gpu` (official PyTorch CUDA runtime base).
- **Checkpoint-format tolerant** — `load_weights()` handles both PyTorch
  Lightning `.ckpt` files (state dict nested under `"state_dict"`, `model.`
  prefixes stripped) and raw `.pth` state dicts.

## Deployment

- [Google Cloud Run](docs/deploy-gcp.md) — build with Cloud Build, sizing
  flags, min-instances trade-offs, why lazy loading matters for cold starts.
- [AWS ECS Fargate + ECR](docs/deploy-aws.md) — task definition, ALB health
  check gotchas, secrets, GPU options.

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
   `app/schemas.py` if the response shape changes. Everything else — probes,
   auth, rate limits, Docker, tests — carries over unchanged.

## Configuration

| Variable          | Default               | Purpose                                        |
| ----------------- | --------------------- | ---------------------------------------------- |
| `API_KEY`         | *(empty = auth off)*  | Required value of the `X-API-Key` header       |
| `ALLOWED_ORIGINS` | localhost dev ports   | Comma-separated CORS allowlist                 |
| `MODEL_NAME`      | `deeplabv3_resnet50`  | torchvision segmentation factory name          |
| `WEIGHTS_PATH`    | *(empty = pretrained)*| Path to custom `.ckpt`/`.pth` weights          |
| `WARM_START`      | *(empty = lazy)*      | `true` to load the model at startup            |
| `MAX_IMAGE_SIDE`  | `1024`                | Downscale bound for uploaded images (px)       |

## License

MIT — see [LICENSE](LICENSE).
