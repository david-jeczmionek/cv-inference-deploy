# Deploying to Google Cloud Run

Cloud Run runs any container listening on `$PORT`, scales to zero and bills
per request. The notes below use placeholder values: substitute your own
project ID and region.

Not deployed as part of this repo, and no build of the images is recorded in
it. Sizing and timing statements are estimates; measure them
in your own account.

## Build and push

Use Cloud Build to build in GCP (no local Docker needed) and push to Artifact
Registry:

```bash
export PROJECT_ID=your-project-id
export REGION=europe-west1
export REPO=containers

# One-time: create the Artifact Registry repo
gcloud artifacts repositories create "$REPO" \
  --repository-format=docker --location="$REGION"

# Build + push
gcloud builds submit \
  --tag "$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/cv-inference:latest" .
```

## API key secret

Create the key before the first deploy: `--allow-unauthenticated` makes the
service public, and without `API_KEY` (and without `AUTH_DISABLED=true`) the
model routes answer 503.

```bash
API_KEY=$(openssl rand -hex 32)
echo "$API_KEY"    # keep it: clients send it as X-API-Key
printf '%s' "$API_KEY" | gcloud secrets create cv-inference-api-key --data-file=-

# The service's runtime service account must be able to read the secret
# (default: the Compute Engine default service account).
RUNTIME_SA="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')-compute@developer.gserviceaccount.com"
gcloud secrets add-iam-policy-binding cv-inference-api-key \
  --member "serviceAccount:$RUNTIME_SA" \
  --role roles/secretmanager.secretAccessor
```

## Deploy

```bash
gcloud run deploy cv-inference \
  --image "$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/cv-inference:latest" \
  --region "$REGION" \
  --memory 4Gi \
  --cpu 2 \
  --concurrency 1 \
  --port 8080 \
  --allow-unauthenticated \
  --set-secrets "API_KEY=cv-inference-api-key:latest" \
  --set-env-vars "MODEL_NAME=deeplabv3_resnet50,ALLOWED_ORIGINS=https://your-frontend.example.com"
```

Sizing guidance:

- `--memory`: estimate, not measured in the container image: a pretrained
  DeepLabV3-ResNet50 with a 1024 px input needs well over 2 GB at peak on CPU
  (activations dominate and grow with image size and with each request in
  flight). Start at 4 Gi and check the instance memory metrics. The
  downloaded weights (about 160 MB) live in instance memory on Cloud Run and
  count against the limit.
- `--cpu 2` or more should lower CPU latency (estimate): torch parallelises
  convolutions across cores.
- `--concurrency`: use 1 unless you have sized memory for more. Requests run
  in parallel threads, each with its own activation memory, so concurrency
  multiplies memory use and slows every request. The app also caps
  simultaneous decodes and forward passes with `MAX_CONCURRENT_INFERENCES`
  (default 1), so each slot holds one decoded upload (about 200 MB at the
  default `MAX_IMAGE_PIXELS`; see [design.md](design.md)), and answers 503 with
  `Retry-After` when the wait exceeds `INFERENCE_QUEUE_TIMEOUT_S`.

## Rate limits

The limits key on the client IP, but the connection reaching the container
comes from Cloud Run's proxy, not the client. Unless uvicorn trusts
`X-Forwarded-For` (`FORWARDED_ALLOW_IPS`), all clients share one bucket per
instance. uvicorn accepts exact IPs, networks in CIDR notation, or `*`.
Prefer the address range of the proxy that reaches the container over `*`,
which trusts any sender. Check the access log for real client addresses, and
put hard limits in front of the service (e.g. Cloud Armor on an external load
balancer) if you need them.

## Why lazy model loading matters here

Cloud Run considers a container healthy as soon as it accepts connections on
`$PORT`, and it enforces a startup timeout. If you load a large model at
import time:

- startup can exceed the timeout and the revision never becomes ready;
- every cold start pays the full load cost even for requests that only hit
  `/healthz` (e.g. platform probes, uptime checks).

With lazy loading, the container binds the port as soon as uvicorn starts,
probes pass, and the model loads on the first real `/predict`. Peak memory is
the same either way. The trade-off: a model that cannot load is found by the
first request, not by the rollout. Configure the probes accordingly:

- **startup/liveness probe** → `/healthz` (always 200 while the process is up)
- **readiness signal for your own monitoring** → `/readyz` (503 until loaded)

Do not use `/readyz` as the startup probe in lazy mode: the model loads on the
first `/predict`, which never arrives while the instance is still starting.
With `WARM_START=true` the model loads in a background thread and the port
opens before it is ready, so the default TCP startup probe passes early and
the first requests wait for the load. To hold traffic until the model is in
memory, add an HTTP startup probe on `/readyz`, e.g.
`--startup-probe httpGet.path=/readyz,httpGet.port=8080,periodSeconds=10,failureThreshold=30`
(failureThreshold × periodSeconds may not exceed 600 s). A failed warm load
keeps `/readyz` at 503, so the instance never becomes ready and is replaced.

The background load needs CPU outside requests: with request-based billing
Cloud Run throttles CPU between requests, so keep the `/readyz` startup probe
(CPU is available while a startup probe runs) or set `--no-cpu-throttling`.
Check the current Cloud Run documentation for the startup-probe limits, which
are longer for GPU services.

## min-instances trade-off

- `--min-instances 0` (default): scale to zero, pay nothing when idle, but the
  first request after idle pays container cold start **plus** the lazy model
  load (the weight download and build; measure it in your account).
- `--min-instances 1`: one instance always warm; combine with `WARM_START=true`
  so the kept-warm instance also has the model in memory, making first-request
  latency consistently low. You pay for the idle instance.

A common pattern: `min-instances 1` + `WARM_START=true` for production,
`min-instances 0` with lazy loading for staging.

## GPU

Cloud Run supports GPU (e.g. `--gpu 1 --gpu-type nvidia-l4`) in supported
regions. Deploy the `Dockerfile.gpu` image. An L4 needs at least
`--cpu 4` and `--memory 16Gi`, and GPU services require instance-based
billing (`--no-cpu-throttling`), so the `--cpu 2 --memory 4Gi` command above
must change too. `Dockerfile.gpu` uses a CUDA 13.2 base image, so check that
the GPU driver on the platform supports it. For sustained heavy load, a GKE
node pool with GPUs may cost less (estimate; compare in your account).
