# Deploying to Google Cloud Run

Cloud Run is a good fit for this template: it runs any container listening on
`$PORT`, scales to zero, and bills per request. The notes below use placeholder
values — substitute your own project ID and region.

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

## Deploy

```bash
gcloud run deploy cv-inference \
  --image "$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/cv-inference:latest" \
  --region "$REGION" \
  --memory 2Gi \
  --cpu 2 \
  --port 8080 \
  --allow-unauthenticated \
  --set-env-vars "MODEL_NAME=deeplabv3_resnet50,ALLOWED_ORIGINS=https://your-frontend.example.com"
```

Sizing guidance:

- `--memory`: a pretrained DeepLabV3-ResNet50 plus torch runtime needs on the
  order of 1.5 GB resident at 1024 px inputs (estimate, not measured here);
  start at 2 Gi and check the instance memory metrics.
- `--cpu 2` (or more) meaningfully reduces CPU inference latency; torch
  parallelises convolutions across cores.
- `--concurrency`: consider lowering it (e.g. `--concurrency 4`) — inference
  is CPU-bound, and high concurrency on one instance just queues requests.

Set the API key as a secret rather than a plain env var:

```bash
echo -n "$(openssl rand -hex 32)" | gcloud secrets create cv-inference-api-key --data-file=-
gcloud run services update cv-inference --region "$REGION" \
  --set-secrets "API_KEY=cv-inference-api-key:latest"
```

## Why lazy model loading matters here

Cloud Run considers a container healthy as soon as it accepts connections on
`$PORT`, and it enforces a startup timeout. If you load a large model at
import time:

- startup can exceed the timeout and the revision never becomes ready;
- the memory spike during weight loading happens before the platform has any
  signal about the container, making OOM kills hard to diagnose;
- every cold start pays the full load cost even for requests that only hit
  `/healthz` (e.g. platform probes, uptime checks).

With lazy loading, the container binds the port as soon as uvicorn starts,
probes pass, and the model loads on the first real `/predict`. Configure the probes accordingly:

- **startup/liveness probe** → `/healthz` (always 200 while the process is up)
- **readiness signal for your own monitoring** → `/readyz` (503 until loaded)

## min-instances trade-off

- `--min-instances 0` (default): scale to zero, pay nothing when idle, but the
  first request after idle pays container cold start **plus** the lazy model
  load (tens of seconds for large models).
- `--min-instances 1`: one instance always warm; combine with `WARM_START=true`
  so the kept-warm instance also has the model in memory, making first-request
  latency consistently low. You pay for the idle instance.

A common pattern: `min-instances 1` + `WARM_START=true` for production,
`min-instances 0` with lazy loading for staging.

## GPU

Cloud Run supports GPU (e.g. `--gpu 1 --gpu-type nvidia-l4`) in supported
regions — deploy the `Dockerfile.gpu` image and keep `--memory` at 16 Gi or
more. For sustained heavy load, a GKE node pool with GPUs is usually more
cost-effective.
