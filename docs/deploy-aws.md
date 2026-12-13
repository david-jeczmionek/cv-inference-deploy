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
  "executionRoleArn": "arn:aws:iam::123456789012:role/ecsTaskExecutionRole",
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

The execution role is what lets Fargate pull from ECR, write to CloudWatch
Logs (`awslogs`) and resolve `secrets`: attach the managed
`AmazonECSTaskExecutionRolePolicy` and allow `secretsmanager:GetSecretValue`
on the API-key secret.

Sizing: 1 vCPU / 4 GB is a workable floor for DeepLabV3-ResNet50 on CPU;
Fargate couples CPU and memory tiers, so going to 2 vCPU also buys you lower
latency.

## Service + load balancer

- Create an ECS service from the task definition with `desiredCount >= 1`.
- Put it behind an ALB target group (target type `ip`, port 8080).
- **Point the ALB health check at `/healthz`, not `/readyz`, in the default
  lazy mode.** The model loads on the first `/predict`, and an unhealthy
  target never receives that request, so a `/readyz` health check would keep
  fresh tasks unhealthy and ECS would keep replacing them. If you want
  traffic held until the model is warm, set `WARM_START=true` (the model then
  loads in a background thread at startup) and point the ALB health check at
  `/readyz`, with a `healthCheckGracePeriodSeconds` that covers the torch
  import, the ~160 MB weight download and the model build. A failed warm load
  keeps `/readyz` at 503, so ECS replaces that task after the grace period.
- Container-level health checks plus ALB checks are complementary: the former
  restarts wedged containers, the latter gates traffic. Keep the container
  health check on `/healthz`; it answers a few seconds after start (the torch
  import) in both modes, which the `startPeriod` above covers.

## Notes

- **Secrets**: keep `API_KEY` in Secrets Manager (as above) or SSM Parameter
  Store — never in the task definition JSON committed to git.
- **Scaling**: target-tracking on `ALBRequestCountPerTarget` works well for
  request-driven inference; CPU-based tracking lags bursty traffic.
- **GPU**: Fargate has no GPUs. For GPU inference on AWS use ECS on EC2 with
  a `g5`/`g6` instance type and the `Dockerfile.gpu` image, or SageMaker
  real-time endpoints if you want managed autoscaling per model.
- **Rate limits**: the limits key on the client IP. Behind the ALB, uvicorn
  sees the load balancer's address unless it trusts `X-Forwarded-For`, so all
  clients share one bucket per task. ALB node addresses change, and uvicorn
  0.24 accepts exact IPs or `*`, so the practical setting is
  `FORWARDED_ALLOW_IPS=*` with the task's security group admitting only the
  ALB. With `*` uvicorn uses the first `X-Forwarded-For` entry, which clients
  can set, so put hard limits in AWS WAF (rate-based rules) if you need them.
- **Cold starts**: Fargate task launch includes pulling the image, which is
  several GB here (see the README on CUDA wheels); measure launch time in
  your account. Keep at least one task running for latency-sensitive
  workloads and rely on lazy loading only for the model itself.
