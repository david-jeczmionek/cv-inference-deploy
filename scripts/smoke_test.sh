#!/usr/bin/env bash
# Builds the CPU image and checks it end to end with random weights (no download): /healthz, then
# /predict on a generated PNG, with the container listening on a non-default $PORT. CI's docker
# job runs this; it needs Docker, curl and network access for the build.
#
#   ./scripts/smoke_test.sh            # IMAGE=cv-inference:smoke HOST_PORT=18080 by default
set -euo pipefail

IMAGE="${IMAGE:-cv-inference:smoke}"
HOST_PORT="${HOST_PORT:-18080}"
CONTAINER=cv-inference-smoke
WORK="$(mktemp -d)"
chmod 777 "$WORK"  # the image runs as uid 1000
trap 'docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; rm -rf "$WORK"' EXIT

docker build -t "$IMAGE" .

# Random-weights checkpoint and a test image, made inside the image (no torch needed on the host).
docker run --rm -v "$WORK":/work -v "$PWD/scripts":/app/scripts:ro "$IMAGE" \
  python scripts/random_weights.py /work/random.pth
docker run --rm -v "$WORK":/work "$IMAGE" \
  python -c "from PIL import Image; Image.new('RGB', (96, 64), (120, 160, 200)).save('/work/test.png')"

docker run -d --name "$CONTAINER" -p "127.0.0.1:$HOST_PORT:9000" -v "$WORK":/weights:ro \
  -e PORT=9000 -e AUTH_DISABLED=true -e WEIGHTS_PATH=/weights/random.pth "$IMAGE"

for _ in $(seq 60); do
  curl -fsS "http://127.0.0.1:$HOST_PORT/healthz" >/dev/null 2>&1 && break
  sleep 2
done
curl -fsS "http://127.0.0.1:$HOST_PORT/healthz" | grep -q '"status":"ok"'
curl -fsS -X POST -F "file=@$WORK/test.png" "http://127.0.0.1:$HOST_PORT/predict" > "$WORK/predict.json"
python3 - "$WORK/predict.json" <<'PY'
import json, sys
body = json.load(open(sys.argv[1]))
assert (body["width"], body["height"]) == (96, 64), body
assert abs(sum(body["class_histogram"].values()) - 1) < 0.01, body
print("predict ok:", body["model_name"], body["class_histogram"], f"{body['inference_ms']} ms")
PY
curl -fsS "http://127.0.0.1:$HOST_PORT/readyz" | grep -q '"ready":true'
echo "smoke test passed"
