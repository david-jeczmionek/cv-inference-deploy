# cv-inference-deploy

[![CI](https://github.com/david-jeczmionek/cv-inference-deploy/actions/workflows/ci.yml/badge.svg)](https://github.com/david-jeczmionek/cv-inference-deploy/actions/workflows/ci.yml)

A template for serving a PyTorch computer-vision model over HTTP with FastAPI
and Docker. It includes lazy model loading, separate liveness and readiness
probes, API-key auth that fails closed, an upload-size limit, rate limiting, a cross-origin (CORS) allowlist,
a 503 when torch is missing, and CPU and GPU Dockerfiles. The bundled demo
serves torchvision's pretrained `deeplabv3_resnet50` semantic segmentation
model: 21 classes (background plus the 20 Pascal VOC categories), trained by
torchvision on the subset of COCO that contains those categories.

- Tests: 77, CPU only, no downloads (see [Tests](#tests)). The committed log,
  `results/pytest.txt`, is older and records 63; `make test-log` rewrites it.
- Probes: `/healthz` (liveness) and `/readyz` (readiness, 503 until the model
  is loaded).
- Not measured here: segmentation accuracy and latency. CI does not build
  the Docker images and no image build is recorded in this repo, so build
  the CPU image yourself to check it. The GPU image, the first-request weight
  download and both cloud deployments are untested.

![The API's answer for one photo: input, returned class mask and the mask over the input](docs/images/example_prediction.png)

*One `POST /predict?include_mask=true` to the API on an Apple M3 Pro: the motorbike gets 31.7% of
the 741 x 497 pixels, everything else is background. Made with
`python examples/example_prediction.py <image>` against a running API. Which device the model ran
on was not recorded: `make run` on Apple silicon uses MPS (`select_device()` prefers CUDA, then
MPS, then the CPU), the Docker image the CPU. Photo: Middlebury 2014 stereo dataset, "Motorcycle"
left view (Scharstein et al. 2014); it is not covered by this repo's MIT licence (see
[Data sources and licences](#data-sources-and-licences)).*

## What it does

```text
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
- **API-key auth that fails closed**: `X-API-Key` header, checked against
  the `API_KEY` env var (constant-time comparison). With `API_KEY` unset,
  `/predict` and `/model/info` answer 503 unless `AUTH_DISABLED=true`, which
  is for local development and logs a warning at startup. A set `API_KEY` is
  always enforced.
- **Rate limiting**: slowapi; by default `/predict` 10/minute and
  `/model/info` 60/minute per client IP. The limits apply after the API-key
  check, so requests rejected with 401 are not counted (see Limitations).
- **Upload bounds**: a `POST /predict` with a `Content-Length` above
  `MAX_UPLOAD_BYTES` (50 MB) gets 413 and one without `Content-Length`
  (chunked) gets 411, from a middleware, before the multipart body is read.
  Images with more than `MAX_IMAGE_PIXELS` pixels are rejected with 413 from
  the image header, before decoding; `MAX_IMAGE_SIDE` then bounds the size
  used for inference.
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
make test        # CPU only, no downloads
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

**The committed test log is out of date.** The suite has 77 tests;
[results/pytest.txt](results/pytest.txt), the last recorded full run (`63
passed`; torch 2.15.0, torchvision 0.29.2, fastapi 0.168.0, Python 3.11,
macOS arm64), predates 14 of them. `make test-log`, in the venv from the
Quick start, reruns the suite and rewrites the file with the versions used.

## Quick start

Prerequisites: Python 3.11 (the version CI tests; others are untested) and
`make` for the tests; Docker with Compose v2 for the container. Tested on
macOS arm64 (Apple M3 Pro). A few GB of disk for the venv and the CPU image,
no GPU, no credentials.

Tests, from `git clone` to a passing `make test`:

```bash
git clone https://github.com/david-jeczmionek/cv-inference-deploy.git
cd cv-inference-deploy
python3.11 -m venv .venv && source .venv/bin/activate
make install        # downloads torch and torchvision from PyPI
make test
make lint           # ruff check and ruff format --check
```

The service in Docker (needs internet for the 160 MB weights on the first
prediction):

```bash
cp .env.example .env            # then set AUTH_DISABLED=true in .env for a local run
docker compose up --build -d    # port 8080 must be free
```

The API answers `/healthz` once the torch import finishes; the pretrained
weights (about 160 MB) are downloaded and loaded on the first prediction
request. Replace `sample.jpg` below with any photo, or create a synthetic one
(it segments as all background, which still exercises the whole path):

```bash
python3 -c "from PIL import Image, ImageDraw; im = Image.new('RGB', (640, 480), (120, 160, 200)); ImageDraw.Draw(im).ellipse((200, 100, 440, 400), fill=(200, 150, 120)); im.save('sample.jpg')"
```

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

# With auth enabled (set API_KEY=<your key> in .env, then docker compose up -d --force-recreate):
# load .env into this shell first
set -a; . ./.env; set +a
curl -X POST "http://localhost:8080/predict" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@sample.jpg"

docker compose down         # stop and remove the container
```

Interactive API docs: http://localhost:8080/docs

### Reproducing the results

This repo has no accuracy or benchmark numbers. The claims it makes are that
the tests pass, the probe and auth behaviour, and the example figure.

| Claim | Command | Needs |
| ----- | ------- | ----- |
| The tests pass ([results/pytest.txt](results/pytest.txt), the last recorded run) | `make test`; `make test-log` also rewrites the log | Python 3.11 venv, PyPI access |
| `/healthz` 200, `/readyz` 503 then 200 after the first predict, 401 without the key and 200 with it (also covered by the tests) | the `curl` commands above | the weights, or any `WEIGHTS_PATH` checkpoint |
| Example figure at the top (`docs/images/example_prediction.png`) | `make run`, then `python examples/example_prediction.py <image> --out docs/images/example_prediction.png` | a running API with the weights |

Not recorded here: a build of either Docker image (`docker compose build`
builds the CPU one; the GPU one needs an NVIDIA GPU), the cloud deployments,
and the weight download itself (the example figure was made with a local copy
of the same checkpoint).

### Local development (no Docker)

Tested on Python 3.11 (CI and the CPU image); other versions are not tested.

```bash
make run                                 # uvicorn on port 8080 with AUTH_DISABLED=true, after the venv steps above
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

## Swap in your own model and configuration

`MODEL_NAME` selects any `torchvision.models.segmentation` factory, and
`WEIGHTS_PATH` loads your own `.ckpt`, `.pth` or `.pt` fine-tuned weights
(set `NUM_CLASSES` and `CLASS_NAMES` to match). Every setting is an optional
environment variable; a malformed value stops startup. The full recipe for
custom models and the table of all variables with defaults are in
[docs/customisation.md](docs/customisation.md); `.env.example` lists them too.

## Repository layout

```text
app/main.py           FastAPI app: probes, auth, rate limits, CORS, /predict
app/model.py          lazy model singleton, weight loading, pre/post-processing
app/config.py         environment-variable parsing
app/schemas.py        pydantic response models
tests/test_api.py     API, config and checkpoint tests (CPU, no downloads)
examples/             example_prediction.py: send an image to a running API, draw the mask
docs/                 deployment notes (Cloud Run, ECS Fargate), customisation and settings
results/pytest.txt    output of the last recorded full test run (make test-log)
Dockerfile            CPU image (python:3.11-slim, CPU torch wheels, non-root)
Dockerfile.gpu        GPU image (pytorch/pytorch CUDA runtime base)
docker-compose.yml    local run of the CPU image
Makefile              help, install, test, test-log, lint, format, run
pyproject.toml        ruff configuration
.env.example          every setting, empty or commented out
.github/workflows/    CI: make lint and make test on ubuntu-latest, Python 3.11
requirements.txt      pinned runtime dependencies (installed in the images)
requirements-dev.txt  runtime + test and lint dependencies
```

## Limitations

- CI runs the tests only. It does not build either Docker image, and no
  build of either image with the current pins is recorded in this repo. The
  GPU base image tag (`pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime`) has
  not been pulled for this repo (no NVIDIA GPU available); check that it
  exists and suits your driver, or pass another with
  `--build-arg BASE_IMAGE=...`.
- The rate limiter keeps counts in process memory and keys on the client IP.
  Each instance counts separately, and behind a load balancer uvicorn only
  trusts `X-Forwarded-For` from 127.0.0.1 by default, so all clients share one
  bucket unless you set `FORWARDED_ALLOW_IPS` (or `--forwarded-allow-ips`) to
  the proxy's addresses or CIDR range. Prefer a range over `*`, which trusts
  any sender. Requests rejected with 401 are not counted, so the app does not
  throttle key guessing. Treat these limits as best-effort and enforce hard
  limits at the load balancer, WAF or API gateway.
- The upload limit relies on `Content-Length`: uvicorn delivers no more body
  than the header announces, and uploads without it are refused. Bodies
  under `MAX_UPLOAD_BYTES` are still received and parsed (spooled to a
  temporary file) before the API-key check, so unauthenticated requests up
  to that size are spooled too; cap the request size at the proxy as well.
- Concurrent requests each run a full forward pass and hold their own
  activation memory. `MAX_CONCURRENT_INFERENCES` (default 1) bounds this per
  process; there is no queue beyond waiting for a slot. Memory and latency
  per request are not measured in this repo.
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
- **Example figure photo**: the "Motorcycle" left view of the Middlebury 2014 stereo dataset
  (https://vision.middlebury.edu/stereo/data/scenes2014/; cite Scharstein et al. 2014), used for
  research and shown with attribution. It is in this repo only as part of
  `docs/images/example_prediction.png` and is not covered by the MIT licence; this repo records no
  other licence for it, so check the dataset's terms before reusing the figure.
- References:
  - Scharstein, D. et al. (2014). High-resolution stereo datasets with subpixel-accurate ground
    truth. GCPR 2014, LNCS 8753, 31-42.
  - Chen, L.-C., Papandreou, G., Schroff, F., Adam, H. (2017). Rethinking
    Atrous Convolution for Semantic Image Segmentation. arXiv:1706.05587.
  - He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for
    Image Recognition. CVPR 2016. arXiv:1512.03385.
  - Lin, T.-Y. et al. (2014). Microsoft COCO: Common Objects in Context.
    ECCV 2014. arXiv:1405.0312.
  - Everingham, M. et al. (2010). The Pascal Visual Object Classes (VOC)
    Challenge. International Journal of Computer Vision 88(2), 303–338.

## Licence

MIT, see [LICENSE](LICENSE), for the code and documentation. Not covered: the Middlebury photo
inside `docs/images/example_prediction.png` and the downloaded model weights (see
[Data sources and licences](#data-sources-and-licences)).
