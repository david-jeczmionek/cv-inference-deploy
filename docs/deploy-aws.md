# Deploying to AWS (ECS Fargate + ECR)

Fargate runs containers without managing EC2 instances. The flow: push the
image to ECR, define a task, run it behind an Application Load Balancer.
Placeholder values throughout — substitute your account ID and region.

## Push to ECR

```bash
export AWS_ACCOUNT_ID=123456789012
export AWS_REGION=eu-west-1
export ECR_REPO=cv-inference

aws ecr create-repository --repository-name "$ECR_REPO" --region "$AWS_REGION"

aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin \
    "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"

docker build -t "$ECR_REPO" .
docker tag "$ECR_REPO:latest" \
  "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPO:latest"
docker push "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPO:latest"
```

Building on Apple Silicon? Add `--platform linux/amd64` to the build (Fargate
x86 is the default; Graviton needs an arm64 image and `runtimePlatform`).

## Task definition (essentials)

```json
{
  "family": "cv-inference",
  "requiresCompatibilities": ["FARGATE"],
  "networkMode": "awsvpc",
  "cpu": "1024",
  "memory": "4096",
  "containerDefinitions": [
    {
      "name": "api",
      "image": "123456789012.dkr.ecr.eu-west-1.amazonaws.com/cv-inference:latest",
      "portMappings": [{ "containerPort": 8080 }],
      "environment": [
        { "name": "MODEL_NAME", "value": "deeplabv3_resnet50" }
      ],
      "secrets": [
        {
          "name": "API_KEY",
          "valueFrom": "arn:aws:secretsmanager:eu-west-1:123456789012:secret:cv-inference-api-key"
        }
      ],
      "healthCheck": {
        "command": ["CMD-SHELL", "python -c \"import urllib.request; urllib.request.urlopen('http://localhost:8080/healthz')\" || exit 1"],
        "interval": 15,
        "timeout": 5,
        "retries": 3,
        "startPeriod": 30
      },
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "/ecs/cv-inference",
          "awslogs-region": "eu-west-1",
          "awslogs-stream-prefix": "api"
        }
      }
    }
  ]
}
```

Sizing: 1 vCPU / 4 GB is a workable floor for DeepLabV3-ResNet50 on CPU;
Fargate couples CPU and memory tiers, so going to 2 vCPU also buys you lower
latency.

## Service + load balancer

- Create an ECS service from the task definition with `desiredCount >= 1`.
- Put it behind an ALB target group (target type `ip`, port 8080).
- **Point the ALB health check at `/healthz`, not `/readyz`.** The model loads
  lazily; a readiness-based health check would mark fresh tasks unhealthy and
  the service would flap. If you want traffic held until the model is warm,
  set `WARM_START=true` and use `/readyz` with a generous
  `healthCheckGracePeriodSeconds` instead.
- Container-level health checks plus ALB checks are complementary: the former
  restarts wedged containers, the latter gates traffic.

## Notes

- **Secrets**: keep `API_KEY` in Secrets Manager (as above) or SSM Parameter
  Store — never in the task definition JSON committed to git.
- **Scaling**: target-tracking on `ALBRequestCountPerTarget` works well for
  request-driven inference; CPU-based tracking lags bursty traffic.
- **GPU**: Fargate has no GPUs. For GPU inference on AWS use ECS on EC2 with
  a `g5`/`g6` instance type and the `Dockerfile.gpu` image, or SageMaker
  real-time endpoints if you want managed autoscaling per model.
- **Cold starts**: Fargate task launch (image pull + boot) commonly takes
  30–60 s for images of this size; keep at least one task running for
  latency-sensitive workloads and rely on lazy loading only for the model
  itself.
