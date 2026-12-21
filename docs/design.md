# Design notes

What each part of the service does and why, the request path, and the limitations in detail. The README has the summary.

## Features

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
- **Checks before the body is read**: FastAPI parses a multipart upload
  (spooling it to a temporary file) before it resolves a route's
  dependencies, so a check made there comes after the whole upload. The
  `RequestGate` middleware in `app/main.py` therefore answers `POST /predict`
  and `GET /model/info` from the request headers first, in this order: the
  API key, then (for `/predict`) the upload size, then the rate limit. The
  tests feed the app a 5 MB body and check that a request without the key
  gets 401 without the app reading any of it. The checks also apply behind a
  `--root-path` prefix: the middleware strips it the way the router does.
- **API-key auth that fails closed**: `X-API-Key` header, checked against
  the `API_KEY` env var (constant-time comparison), 401 when missing or
  wrong. With `API_KEY` unset, `/predict` and `/model/info` answer 503
  unless `AUTH_DISABLED=true`, which is for local development and logs a
  warning at startup. A set `API_KEY` is always enforced. The routes'
  dependency repeats the check after the body is parsed, in case the
  middleware is ever taken out.
- **Rate limiting**: by default `/predict` 10/minute and `/model/info`
  60/minute per client IP, fixed windows, counted in slowapi's limiter. Over
  the limit the answer is 429 with `Retry-After`, before the body is read.
  Requests refused at the key check (401, 503) or the `Content-Length` check
  (400, 411, 413) are not counted; every other request to the two routes is,
  whatever its outcome (see the limitations below).
- **Upload bounds**: a `POST /predict` with a `Content-Length` above
  `MAX_UPLOAD_BYTES` (50 MB) gets 413 and one without `Content-Length`
  (chunked) gets 411, before the body is read.
  Images with more than `MAX_IMAGE_PIXELS` pixels are rejected with 413 from
  the image header, before decoding. The pixels are decoded only once the
  request holds an inference slot, and freed before the slot is released, so
  at most `MAX_CONCURRENT_INFERENCES` decoded uploads exist at a time
  (`tests/test_api.py` posts eight large images at once with two slots).
  `MAX_IMAGE_SIDE` then bounds the size used for inference.
- **CORS allowlist from env**: `ALLOWED_ORIGINS` comma-separated; defaults to
  localhost dev ports, not `*`. Browsers may send `X-Request-ID` and read it
  from the response.
- **Request IDs, request log and metrics** (no extra dependency): every
  response carries `X-Request-ID`. An incoming one of 1 to 128 characters
  from `A-Z a-z 0-9 . _ -` is kept; anything else is replaced by a random
  ID. When the response is done, the `cv-inference.requests` logger writes
  one JSON line with the ID, method, route, status and duration in ms.
  `/metrics` serves, in the Prometheus text format, `http_requests_total`
  by route, method and status and the `http_request_duration_seconds`
  histogram by route (buckets from 10 ms to 60 s). The duration runs from
  the request reaching the app to the end of the response, so it includes
  reading the upload and waiting for an inference slot. Route labels are
  route templates, with `unmatched` for unknown paths and `OTHER` for
  unusual methods, so the number of series stays bounded. Requests refused
  before the body is read are logged and counted like the others.
- **`/metrics` without a key**: like the probes, it is for the platform
  (here, a Prometheus scraper), and it holds only counts and timings: no
  client addresses, request IDs or payloads. It does show traffic volume and
  error rates, so keep it off the public internet (see the limitations).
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


## Request path

Requests flow through CORS and the header checks (API key, upload size,
rate limit); only then is the upload read and parsed, and the route calls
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
  threads. On Apple MPS the forward passes run one at a time whatever the
  setting: concurrent ones hung or crashed the process in the benchmark
  ([performance.md](performance.md)).
- `TORCHSCRIPT=true` serves the model scripted and frozen with `torch.jit` on
  the CPU; a test checks that its logits match eager mode at two input sizes.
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

## Limitations in detail

- CI builds the CPU image and smoke-tests it (`scripts/smoke_test.sh`). The
  GPU image is not built anywhere: its base tag
  (`pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime`) exists on Docker Hub
  (linux/amd64 only) but needs an NVIDIA GPU to be useful; check that it suits
  your driver, or pass another with
  `--build-arg BASE_IMAGE=...`. Neither base image is pinned by digest.
- The rate limiter keeps counts in process memory and keys on the client IP.
  Each instance counts separately, and behind a load balancer uvicorn only
  trusts `X-Forwarded-For` from 127.0.0.1 by default, so all clients share one
  bucket unless you set `FORWARDED_ALLOW_IPS` (or `--forwarded-allow-ips`) to
  the proxy's addresses or CIDR range. Prefer a range over `*`, which trusts
  any sender. Requests rejected with 401 are not counted, so the app does not
  throttle key guessing. Treat these limits as best-effort and enforce hard
  limits at the load balancer, WAF or API gateway.
- The upload limit relies on `Content-Length`: uvicorn delivers no more body
  than the header announces, and uploads without it are refused. Decided
  before the body is read: the API key, the declared size and the rate
  limit. A request that passes all three is read in full (spooled to a
  temporary file) before anything else is checked, such as whether it is an
  image, so each client IP with the key can upload up to its rate limit times
  `MAX_UPLOAD_BYTES` per window (10 x 50 MB a minute by default). Cap the
  request size at the proxy as well.
- Each inference slot holds one decoded upload and the activations of one
  forward pass. Pillow stores a decoded RGB image at 4 bytes per pixel, so an
  upload at the default `MAX_IMAGE_PIXELS` (50 million) takes about 200 MB
  before it is scaled down to `MAX_IMAGE_SIDE`, twice that for a moment if it
  carries an EXIF rotation. `MAX_CONCURRENT_INFERENCES` (default 1) bounds
  both per process; requests waiting for a slot hold only their upload,
  spooled to a temporary file, and there is no queue beyond that wait.
  Latency and peak memory per setting are in [performance.md](performance.md),
  measured on a 1600 x 1200 input; a larger upload adds its decoded size per
  slot.
- The metrics are kept in process memory: they restart at zero with the
  process, and with several uvicorn workers each worker serves its own
  `/metrics`. On a public endpoint (Cloud Run with unauthenticated
  invocations, an internet-facing ALB) `/metrics` is public too; block the
  path at the load balancer or gateway if that matters.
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
