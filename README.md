# cv-inference-deploy

[![CI](https://github.com/david-jeczmionek/cv-inference-deploy/actions/workflows/ci.yml/badge.svg)](https://github.com/david-jeczmionek/cv-inference-deploy/actions/workflows/ci.yml)

A FastAPI and Docker service for a PyTorch segmentation model, with the measurements to size it.

- **Serves** torchvision's `deeplabv3_resnet50` (or any torchvision segmentation model, or your
  own checkpoint) behind API-key auth that fails closed, an upload-size limit and per-IP rate
  limits, all three checked from the headers before the body is read, a CORS allowlist and
  separate liveness and readiness probes.
- **Measured** on an Apple M3 Pro (torch 2.14.1): the median call at the default 1024 px side
  takes 2561 ms on the CPU and 734 ms on MPS, with a 2432 MB peak RSS on the CPU; at 512 px,
  880 ms and 151 ms ([docs/performance.md](docs/performance.md), [results/latency.json](results/latency.json)).
- **Found by measuring**: concurrent forward passes on MPS crashed or hung the process in all 12
  attempts, so the service runs them one at a time there; TorchScript gave no speedup on this CPU
  (eager over TorchScript 0.96); on the CPU, 4 concurrent calls raise throughput from 1.14 to
  1.93 calls/s while each call takes 2.2 times as long.
- **Checked** by 94 tests (CPU only, no downloads). A CI job is also defined that builds the CPU
  image and smoke-tests `/healthz` and `/predict` with random weights on a non-default `$PORT`
  (`scripts/smoke_test.sh`); it passes on GitHub Actions.

![Latency per image side and throughput per concurrency, CPU eager, CPU TorchScript and MPS](docs/images/latency.png)

*`app.model.predict` on a 1600 x 1200 input with random weights, one fresh process per setting.
Bars: p50 per call, whiskers: p95. The MPS line runs one forward pass at a time; the note at the
bottom is what happened without that lock. Setup, tables and a second run:
[docs/performance.md](docs/performance.md).*

## What it does

```text
                        +----------------------------------------------+
                        |                 Container                    |
                        |                                              |
  client --POST /predict-->  FastAPI (app/main.py)                     |
    |       X-API-Key    |    |  CORS - auth - size - rate limit       |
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
  scraper  -GET /metrics->  Prometheus counts, latency histogram       |
                        +----------------------------------------------+
```

Top: the `/predict` path; the key, the upload size and the rate limit are checked from the
headers before the body is read, and the model loads on first use. Bottom: the two probes and
`/metrics`. Each point below is explained in [docs/design.md](docs/design.md).

- **Probes**: `/healthz` is 200 while the process is up; `/readyz` is 503 until the model is in
  memory. The model loads on the first request, or in the background at startup with
  `WARM_START=true`, so the port opens at once either way.
- **Auth**: `X-API-Key` against `API_KEY` (constant-time), checked before the body is read and
  again by the routes. Without a key the model routes answer 503 unless `AUTH_DISABLED=true`,
  which is for local development.
- **Upload bounds**: bodies over `MAX_UPLOAD_BYTES` (50 MB) get 413 and bodies without
  `Content-Length` get 411 before the body is read; images over `MAX_IMAGE_PIXELS` get 413 from
  the image header, before decoding.
- **Bounded inference**: at most `MAX_CONCURRENT_INFERENCES` uploads are decoded and run at a
  time (one forward pass at a time on MPS); a request waiting for a slot holds only its spooled
  upload and the image header. A 503 with `Retry-After` when the wait runs out, and
  `MAX_IMAGE_SIDE` to cap the inference size.
- **Rate limits and CORS**: per-IP limits on `/predict` and `/model/info`, checked before the
  body is read (429 with `Retry-After`; slowapi keeps the counts), and an `ALLOWED_ORIGINS`
  allowlist that defaults to localhost ports, not `*`.
- **Your model**: `MODEL_NAME` picks any torchvision segmentation factory and `WEIGHTS_PATH`
  loads a `.ckpt` (Lightning), `.pth` or `.pt` checkpoint, auxiliary heads dropped.
  `TORCHSCRIPT=true` serves it scripted and frozen on the CPU.
- **Images**: `Dockerfile` (python-slim, CPU torch wheels, non-root, listens on `$PORT`, 8080 by
  default) and `Dockerfile.gpu` (PyTorch CUDA runtime base).
- **Missing torch**: the service still starts and the model routes answer 503; a malformed
  setting stops startup with an error.
- **Observability**: every response carries an `X-Request-ID` (a sane incoming one is kept),
  every request logs one JSON line (ID, method, route, status, duration), and `/metrics` serves
  request counts by route and status and a latency histogram in the Prometheus text format,
  without a key, like the probes.

![The API's answer for one photo: input, returned class mask and the mask over the input](docs/images/example_prediction.png)

*One `POST /predict?include_mask=true` on an Apple M3 Pro with the pretrained weights: the
motorbike gets 31.7% of the 741 x 497 pixels, everything else is background. Made with
`python examples/example_prediction.py <image>` against a running API. Photo: Middlebury 2014
stereo dataset, "Motorcycle" left view (Scharstein et al. 2014), not covered by this repo's MIT
licence (see [Data sources and licences](#data-sources-and-licences)).*

## Tests

```bash
make test        # CPU only, no downloads
```

94 tests. The predict tests inject a dummy model; the checkpoint, TorchScript and random-weights
tests build small torchvision models with random weights. Preprocessing is checked against
hand-computed values and against torchvision's own `transforms()`; the auth, upload-limit,
probe, concurrency and Docker-command behaviour each have their own tests. `make test` sets
`REQUIRE_MODEL_STACK=1`, so a broken torch install fails the run instead of skipping the model
tests.

[results/pytest.txt](results/pytest.txt) is a full run of all 94 tests in a fresh Python 3.11
venv with the exact pins of `requirements-dev.txt` (torch 2.15.0). `make test-log` reruns the
suite and rewrites it, with the clone's path shortened to the repository name.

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

| Claim | Command | Needs |
| ----- | ------- | ----- |
| Latency, throughput and peak RSS ([results/latency.json](results/latency.json), [docs/images/latency.png](docs/images/latency.png)) | `make benchmark` | the venv plus matplotlib; no weights, no network |
| The CPU image builds and serves `/healthz` and `/predict` on `$PORT` | `./scripts/smoke_test.sh` (CI's `docker` job) | Docker, network for the build |
| The tests pass | `make test`; `make test-log` also rewrites [results/pytest.txt](results/pytest.txt) | Python 3.11 venv, PyPI access |
| Example figure (`docs/images/example_prediction.png`) | `make run`, then `python examples/example_prediction.py <image> --out docs/images/example_prediction.png` | a running API with the weights |

### Local development (no Docker)

Tested on Python 3.11 (CI and the CPU image); other versions are not tested.

```bash
make run                                 # uvicorn on port 8080 with AUTH_DISABLED=true, after the venv steps above
```

On Linux x86_64, PyPI's torch is the CUDA build (several GB). CI and the CPU
Dockerfile install the CPU wheels first:
`pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu`.

## Deployment

[Google Cloud Run](docs/deploy-gcp.md) (Cloud Build, sizing, min-instances, cold starts) and
[AWS ECS Fargate + ECR](docs/deploy-aws.md) (task definition, ALB health checks, secrets, GPU
options). Both are written from the platforms' documentation; size memory from
[docs/performance.md](docs/performance.md).

## Swap in your own model and configuration

`MODEL_NAME` selects any `torchvision.models.segmentation` factory, and
`WEIGHTS_PATH` loads your own `.ckpt`, `.pth` or `.pt` fine-tuned weights
(set `NUM_CLASSES` and `CLASS_NAMES` to match). Every setting is an optional
environment variable; a malformed value stops startup. The full recipe for
custom models and the table of all variables with defaults are in
[docs/customisation.md](docs/customisation.md); `.env.example` lists them too.

## Repository layout

```text
app/main.py             FastAPI app: probes, auth, upload limit, rate limits, CORS, request IDs,
                        /metrics, /predict
app/model.py            lazy model singleton, weight loading, TorchScript, pre/post-processing
app/config.py           environment-variable parsing
app/schemas.py          pydantic response models
tests/                  API, config, checkpoint and benchmark-helper tests (CPU, no downloads)
scripts/benchmark.py    latency, throughput and peak RSS -> results/latency.json, docs/images/latency.png
scripts/smoke_test.sh   builds the CPU image and checks /healthz and /predict (CI's docker job)
scripts/random_weights.py  random-weights checkpoint for the benchmark and the smoke test
examples/               example_prediction.py: send an image to a running API, draw the mask
docs/                   design notes, performance, customisation, Cloud Run and ECS Fargate notes
results/                latency.json (+ latency_run1.json, an earlier run), pytest.txt
Dockerfile              CPU image (python:3.11-slim, CPU torch wheels, non-root)
Dockerfile.gpu          GPU image (pytorch/pytorch CUDA runtime base)
docker-compose.yml      local run of the CPU image
Makefile                help, install, test, test-log, lint, format, benchmark, run
.github/workflows/      CI: lint and tests on Python 3.11; build and smoke test of the CPU image
```

## Limitations

Details for each in [docs/design.md](docs/design.md#limitations-in-detail).

- Accuracy is not measured. The service scales the longest side down to `MAX_IMAGE_SIDE`, while
  torchvision evaluates these weights at a 520 px shorter side, so its published figures need
  not hold here.
- The performance figures come from one machine and the torch installed there (2.14.1, not the
  pinned 2.15.0), outside Docker; run `make benchmark` on your target.
- The GPU image is not built in CI, and neither base image is pinned by digest.
- Rate limits are per process and per client IP; behind a proxy set `FORWARDED_ALLOW_IPS`, and
  enforce hard limits at the load balancer or gateway.
- With the default weights every new instance downloads about 160 MB on its first request;
  mount weights and set `WEIGHTS_PATH` to avoid it.
- `torch.load(..., weights_only=True)` refuses checkpoints that pickle Python objects; re-save
  the state dict.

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
