# cv-inference-deploy

[![CI](https://github.com/david-jeczmionek/cv-inference-deploy/actions/workflows/ci.yml/badge.svg)](https://github.com/david-jeczmionek/cv-inference-deploy/actions/workflows/ci.yml)

A template for serving a PyTorch computer-vision model over HTTP with FastAPI
and Docker. It includes lazy model loading, separate liveness and readiness
probes, optional API-key auth, rate limiting, a cross-origin (CORS) allowlist,
a 503 when torch is missing, and CPU and GPU Dockerfiles. The bundled demo
serves torchvision's pretrained `deeplabv3_resnet50` semantic segmentation
model: 21 classes (background plus the 20 Pascal VOC categories), trained by
torchvision on the subset of COCO that contains those categories.

- Tests: 63, CPU only, no downloads (see [Tests](#tests)).
- Probes: `/healthz` (liveness) and `/readyz` (readiness, 503 until the model
  is loaded).
- Not measured here: segmentation accuracy, latency and memory in the
  containers. The pretrained download path and both cloud deployments are
  untested, and the Docker images were not rebuilt in the commit that
  upgraded torch to 2.15.

## What it does

```
                        +----------------------------------------------+
                        |                 Container                    |
                        |                                              |
  client --POST /predict-->  FastAPI (app/main.py)                     |
    |       X-API-Key    |    |  CORS - auth - rate limit              |
    |                    |    v                                        |
    |                    |  app/model.py                               |
    |                    |    lazy singleton --> torch model (eval)    |
    |                    |    (loads on first        |                 |
    |                    |     request, or at        v                 |
    |                    |     startup with     segmentation logits    |
    |                    |     WARM_START)           |                 |
    |<-- class histogram --- postprocess <-----------+                 |
    |   + optional mask  |                                             |
    |                    |                                             |
  platform -GET /healthz->  liveness  (always 200 while process is up) |
  probes   -GET /readyz-->  readiness (503 until model is loaded)      |
                        +----------------------------------------------+
```

Top: the `/predict` path; auth runs before the rate limit and the model loads
on first use. Bottom: the two probes and what each reports.

- **Lazy model loading**: the model is a thread-safe lazy singleton that
  loads on the first request, not at startup, so the port opens within the
  startup-probe timeout and probe-only cold starts do not pay the load. The
  trade-off: a model that cannot load is found by the first request, not by
  the rollout. `WARM_START=true` starts the load in a background thread at
  startup; the port still opens immediately.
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
  model endpoints return 503 instead of crash-looping; the import error is
  logged, not returned. Under a `/healthz` probe such an instance stays in
  rotation and answers 503 to all traffic, so gate on `/readyz` or alert on
  503s. A malformed setting (e.g. `MAX_IMAGE_SIDE=abc`, an unknown
  `MODEL_NAME`, a missing `WEIGHTS_PATH`, `WARM_START=maybe`) stops startup
  with an error instead.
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
- **CPU + GPU images**: `Dockerfile` (python-slim, CPU torch wheels,
  non-root) and `Dockerfile.gpu` (official PyTorch CUDA runtime base).
- **Checkpoint formats**: `load_weights()` handles PyTorch Lightning `.ckpt`
  files (state dict nested under `"state_dict"`, `model.` prefixes stripped)
  and `.pth` or `.pt` files (raw, or nested under `"state_dict"` or `"model"`), and
  drops auxiliary-head tensors (`aux_classifier.*`) that the inference model
  does not have. Tests cover the Lightning and `"state_dict"` layouts on a toy
  model; the `{"model": ...}` layout is covered by a fine-tuned-style
  `deeplabv3_mobilenet_v3_large` checkpoint with an aux head and 3 classes
  served end to end through `/predict`.


## Method

Requests flow through CORS, API-key auth and the rate limiter into
`app/model.py`. The model is a thread-safe lazy singleton; the input image is
converted to RGB, scaled down to `MAX_IMAGE_SIDE` and normalised with the
ImageNet mean and standard deviation. The class map is the argmax of the
logits. `/predict` returns the fraction of pixels per class and, with
`include_mask=true`, the class map as a base64 palettised PNG.

- EXIF orientation is applied before inference, so a portrait phone photo is
  segmented upright and `width`, `height` and the mask follow the displayed
  orientation.
- Only 8-bit images are accepted; 16-bit and floating-point modes get a 415.
- At most `MAX_CONCURRENT_INFERENCES` (default 1) forward passes run at once.
  Further requests wait up to `INFERENCE_QUEUE_TIMEOUT_S` seconds, then get a
  503 with `Retry-After`. `TORCH_NUM_THREADS` optionally caps torch's CPU
  threads.
- A failed model load returns 503 and is reported by `/readyz`; the next
  `/predict` retries it. The pretrained path drops torchvision's
  training-only auxiliary head, which would otherwise run on every request.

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

`width` and `height` are the processed size (after EXIF orientation, with the
longest side scaled down to `MAX_IMAGE_SIDE`), not the upload size. The mask
is a palettised PNG of that size. Each pixel value is a class index into
`classes` from `/model/info`; the palette (the Pascal VOC colour map) is for
preview only. Resize the mask with nearest-neighbour to overlay it on the
original. Histogram fractions are rounded to 4 decimal places, so a class
covering under 0.005% of pixels shows as 0.0 and the fractions need not sum
to exactly 1.

## Tests

```bash
make test        # 63 tests, about 20 s on 3 CPU threads
```

`make test` sets `REQUIRE_MODEL_STACK=1`, so a broken torch install fails
the run instead of skipping the model tests. The predict tests inject a dummy
model into the lazy singleton, and the checkpoint tests build small
torchvision models with random weights. Preprocessing is checked against
hand-computed values and against torchvision's own `transforms()` for the
default weights (the transform object only, nothing is downloaded). Defaults
and boundaries (rate limits, pixel cap, side cap, CORS methods) are pinned by
tests. Not covered: the pretrained-weight download, the Docker images and
any cloud deployment.

Result of the last run (torch 2.15.0, torchvision 0.29.2, fastapi 0.168.0,
Python 3.11, macOS arm64): `63 passed`; raw output in
[results/pytest.txt](results/pytest.txt).

## Quick start

```bash
git clone https://github.com/david-jeczmionek/cv-inference-deploy.git
cd cv-inference-deploy
cp .env.example .env        # optional; every entry in it is empty or commented out
docker compose up --build
```

The API answers `/healthz` once the torch import finishes; the pretrained
weights (about 160 MB) are downloaded and loaded on the first prediction
request. Replace `sample.jpg` below with any photo.

```bash
# Liveness
curl http://localhost:8080/healthz

# Readiness (503 until first predict, or set WARM_START=true)
curl http://localhost:8080/readyz

# Predict: the first call triggers the model load, so it takes a while
curl -X POST "http://localhost:8080/predict" \
  -F "file=@sample.jpg"

# Predict with the segmentation mask, decoded to mask.png
curl -s -X POST "http://localhost:8080/predict?include_mask=true" -F file=@sample.jpg \
  | python3 -c "import sys,json,base64; open('mask.png','wb').write(base64.b64decode(json.load(sys.stdin)['mask_png_base64']))"

# With auth enabled (API_KEY set in .env): load .env into this shell first
set -a; . ./.env; set +a
curl -X POST "http://localhost:8080/predict" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@sample.jpg"
```

Interactive API docs: http://localhost:8080/docs

### Local development (no Docker)

Tested on Python 3.11 (CI and the CPU image). The pins have wheels for
Python 3.10 to 3.12, none for 3.13 or newer.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
make install                             # runtime deps + pytest/httpx2
make test                                # no weight download
make run                                 # uvicorn on port 8080
```

On Linux x86_64, PyPI's torch is the CUDA build (several GB). CI and the CPU
Dockerfile install the CPU wheels first:
`pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu`.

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
   `.ckpt`, `.pth` or `.pt` file (mount it into the container) trained on the
   architecture named by `MODEL_NAME`. The checkpoint's head must have
   `NUM_CLASSES` outputs: 21 by default (the VOC head), so a checkpoint with
   any other class count needs `NUM_CLASSES` set to match (at most 256). Set
   `CLASS_NAMES` (unique names), optionally, `CLASS_NAMES` (comma-separated)
   for the labels the API reports; without `CLASS_NAMES`, 21 classes are
   reported with the VOC names and other counts as `"0"`, `"1"`, ...
   Auxiliary-head tensors from training are ignored. No code changes, but
   the preprocessing assumes 8-bit RGB with ImageNet mean and standard
   deviation; a checkpoint trained otherwise needs a change in `_preprocess()`.
3. **A different architecture entirely**: replace the factory call inside
   `get_model()` with your own model class, and adjust `predict()` /
   `_preprocess()` for your input pipeline and output head (classification,
   detection, ...). Set `CLASS_NAMES` (or edit `VOC_CLASSES`) for your label
   set, and update `app/schemas.py` if the response shape changes. Probes,
   auth, rate limits and the Docker files carry over unchanged; the predict
   tests need a dummy model with your output format.

## Configuration

All settings are optional; an empty value means the default (except
`FORWARDED_ALLOW_IPS`, which uvicorn reads: an empty value trusts no proxy),
and a malformed value stops startup with an error.

| Variable              | Default                | Purpose                                              |
| --------------------- | ---------------------- | ---------------------------------------------------- |
| `API_KEY`             | *(empty = auth off)*   | Required value of the `X-API-Key` header             |
| `ALLOWED_ORIGINS`     | localhost dev ports    | Comma-separated CORS allowlist                       |
| `MODEL_NAME`          | `deeplabv3_resnet50`   | torchvision segmentation factory name                |
| `WEIGHTS_PATH`        | *(empty = pretrained)* | Path to custom `.ckpt`/`.pth`/`.pt` weights          |
| `NUM_CLASSES`         | `21`                   | Output classes of the custom checkpoint              |
| `CLASS_NAMES`         | VOC names for 21       | Comma-separated labels reported by the API           |
| `WARM_START`          | *(empty = lazy)*       | `true` to start loading the model at startup         |
| `MAX_CONCURRENT_INFERENCES` | `1`              | Simultaneous forward passes per process              |
| `INFERENCE_QUEUE_TIMEOUT_S` | `30`             | Seconds a request waits for a slot before a 503      |
| `TORCH_NUM_THREADS`   | *(torch default)*      | Cap on torch CPU threads                             |
| `MAX_IMAGE_SIDE`      | `1024`                 | Longest side (px) used for inference                 |
| `MAX_IMAGE_PIXELS`    | `50000000` (50 million) | Larger uploads are rejected with 413 before decoding |
| `PREDICT_RATE_LIMIT`  | `10/minute`            | Per-client-IP limit on `/predict`                    |
| `INFO_RATE_LIMIT`     | `60/minute`            | Per-client-IP limit on `/model/info`                 |
| `FORWARDED_ALLOW_IPS` | `127.0.0.1`            | Proxies whose `X-Forwarded-For` uvicorn trusts (read by uvicorn; leave unset, not empty) |

## Repository layout

```
app/main.py           FastAPI app: probes, auth, rate limits, CORS, /predict
app/model.py          lazy model singleton, weight loading, pre/post-processing
app/config.py         environment-variable parsing
app/schemas.py        pydantic response models
tests/test_api.py     API, config and checkpoint tests (CPU, no downloads)
docs/                 Cloud Run and ECS Fargate deployment notes
results/pytest.txt    output of the last full test run
Dockerfile            CPU image (python:3.11-slim, CPU torch wheels, non-root)
Dockerfile.gpu        GPU image (pytorch/pytorch CUDA runtime base)
docker-compose.yml    local run of the CPU image
Makefile              install, test, run
.env.example          every setting, empty or commented out
.github/workflows/    CI: make test on ubuntu-latest, Python 3.11
requirements.txt      pinned runtime dependencies (installed in the images)
requirements-dev.txt  runtime + test dependencies
```

## Limitations

- CI runs the tests only. It does not build either Docker image, and neither
  image was rebuilt after the torch 2.15 upgrade. The GPU image has not been
  built or run for this repo.
- The rate limiter keeps counts in process memory and keys on the client IP.
  Each instance counts separately, and behind a load balancer uvicorn only
  trusts `X-Forwarded-For` from 127.0.0.1 by default, so all clients share one
  bucket unless you set `FORWARDED_ALLOW_IPS` (or `--forwarded-allow-ips`) to
  the proxy's addresses or CIDR range. Prefer a range over `*`, which trusts
  any sender. Requests rejected with 401 are not counted, so the app does not
  throttle key guessing. Treat these limits as best-effort and enforce hard
  limits at the load balancer, WAF or API gateway.
- There is no request-body size limit in the app: the multipart body is
  received and parsed (spooled to a temporary file) before both the API-key
  check and the pixel check, so unauthenticated requests are spooled too. Cap
  the request size at the proxy.
- Concurrent requests each run a full forward pass and hold their own
  activation memory. `MAX_CONCURRENT_INFERENCES` (default 1) bounds this per
  process; there is no queue beyond waiting for a slot. Memory and latency
  per request were not measured in the containers.
- With the default weights every new instance downloads about 160 MB from
  download.pytorch.org on its first request and needs outbound internet.
  Mount weights and set `WEIGHTS_PATH` to avoid this.
- Lazy loading moves a load failure from the rollout to the first request;
  see the probe notes above.
- Preprocessing scales the longest side down to `MAX_IMAGE_SIDE` (1024 px by
  default). torchvision evaluates these weights after resizing the shorter
  side to 520 px, so accuracy here can differ from torchvision's published
  figures: 66.4 mIoU and 92.4% pixel accuracy at 520 px (third-party figures
  from the torchvision weight metadata, not reproduced here). Segmentation
  accuracy is not measured in this repo.
- Inputs are converted to 8-bit RGB and normalised with the ImageNet mean and
  standard deviation. A checkpoint trained with other preprocessing needs a
  change in `_preprocess()`.
- `load_weights` calls `torch.load(..., weights_only=True)`, which refuses
  arbitrary pickled objects (the default since torch 2.6; earlier releases
  have open advisories for `torch.load`). A Lightning checkpoint that stores
  non-tensor Python objects fails to load; re-save the state dict with
  `torch.save`.
- The pretrained path always has a 21-class head. A custom checkpoint must
  have a head with `NUM_CLASSES` outputs (21 by default, the VOC head); the
  mask PNG is 8-bit, so at most 256 classes.

## Data sources and licences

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
  - He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for
    Image Recognition. CVPR 2016. arXiv:1512.03385.
  - Lin, T.-Y. et al. (2014). Microsoft COCO: Common Objects in Context.
    ECCV 2014. arXiv:1405.0312.
  - Everingham, M. et al. (2010). The Pascal Visual Object Classes (VOC)
    Challenge. International Journal of Computer Vision 88(2), 303–338.

## Licence

MIT, see [LICENSE](LICENSE).
