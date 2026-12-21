# Customisation and configuration

## Swap in your own model

`app/model.py` is the extension point for code changes.

1. **Different torchvision model**: set `MODEL_NAME` to any
   `torchvision.models.segmentation` factory (`fcn_resnet50`,
   `lraspp_mobilenet_v3_large`, ...). No code changes.
2. **Your own fine-tuned torchvision weights**: set `WEIGHTS_PATH` to a
   `.ckpt`, `.pth` or `.pt` file (mount it into the container) trained on the
   architecture named by `MODEL_NAME`. The checkpoint's head must have
   `NUM_CLASSES` outputs: 21 by default (the VOC head), so a checkpoint with
   any other class count needs `NUM_CLASSES` set to match (at most 256).
   Optionally set `CLASS_NAMES` (comma-separated, unique) for the labels the
   API reports; without it, 21 classes are reported with the VOC names and
   other counts as `"0"`, `"1"`, ...
   Auxiliary-head tensors from training are ignored. No code changes, but
   the preprocessing assumes 8-bit RGB with ImageNet mean and standard
   deviation; a checkpoint trained otherwise needs a change in `_preprocess()`.
3. **A different architecture entirely**: replace the factory call inside
   `_load_model()` with your own model class, and adjust `predict()` /
   `_preprocess()` for your input pipeline and output head (classification,
   detection, ...). Set `CLASS_NAMES` (or edit `VOC_CLASSES`) for your label
   set, and update `app/schemas.py` if the response shape changes. Probes,
   auth, rate limits and the Docker files carry over unchanged; the predict
   tests need a dummy model with your output format. A new route that needs
   the key takes `dependencies=[Depends(verify_api_key)]` and an entry in
   `RATE_LIMITS` in `app/main.py`, which is how the middleware finds the
   routes to check before the body is read; a test checks that the two
   agree.

## Configuration

All settings are optional; an empty value means the default (except
`FORWARDED_ALLOW_IPS`, which uvicorn reads: an empty value trusts no proxy),
and a malformed value stops startup with an error.

| Variable              | Default                | Purpose                                              |
| --------------------- | ---------------------- | ---------------------------------------------------- |
| `API_KEY`             | *(empty)*              | Required value of the `X-API-Key` header             |
| `AUTH_DISABLED`       | *(empty = false)*      | `true` serves without a key (local only); without it and without `API_KEY` the model routes answer 503 |
| `MAX_UPLOAD_BYTES`    | `50000000` (50 MB)     | Larger `POST /predict` bodies are rejected with 413 before they are read |
| `ALLOWED_ORIGINS`     | localhost dev ports    | Comma-separated CORS allowlist                       |
| `MODEL_NAME`          | `deeplabv3_resnet50`   | torchvision segmentation factory name                |
| `WEIGHTS_PATH`        | *(empty = pretrained)* | Path to custom `.ckpt`/`.pth`/`.pt` weights          |
| `NUM_CLASSES`         | `21`                   | Output classes of the custom checkpoint              |
| `CLASS_NAMES`         | VOC names for 21       | Comma-separated labels reported by the API           |
| `WARM_START`          | *(empty = lazy)*       | `true` to start loading the model at startup         |
| `MAX_CONCURRENT_INFERENCES` | `1`              | Uploads decoded and run at the same time per process (on Apple MPS the forward passes still run one at a time); each holds its decoded image, up to 4 bytes per pixel |
| `INFERENCE_QUEUE_TIMEOUT_S` | `30`             | Seconds a request waits for a slot before a 503      |
| `TORCH_NUM_THREADS`   | *(torch default)*      | Cap on torch CPU threads                             |
| `TORCHSCRIPT`         | *(empty = false)*      | `true` serves the model scripted and frozen with `torch.jit` on the CPU (eager elsewhere); no speedup on an Apple M3 Pro ([performance.md](performance.md)) |
| `MAX_IMAGE_SIDE`      | `1024`                 | Longest side (px) used for inference                 |
| `MAX_IMAGE_PIXELS`    | `50000000` (50 million) | Larger uploads are rejected with 413 before decoding |
| `PREDICT_RATE_LIMIT`  | `10/minute`            | Per-client-IP limit on `/predict`                    |
| `INFO_RATE_LIMIT`     | `60/minute`            | Per-client-IP limit on `/model/info`                 |
| `FORWARDED_ALLOW_IPS` | `127.0.0.1`            | Proxies whose `X-Forwarded-For` uvicorn trusts (read by uvicorn; leave unset, not empty) |
