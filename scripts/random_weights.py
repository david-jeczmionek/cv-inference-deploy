"""Write a checkpoint with random weights for the model the app would serve.

The model is built the way app.model builds one for WEIGHTS_PATH (MODEL_NAME,
NUM_CLASSES / CLASS_NAMES, no pretrained weights), so serving the file
exercises the whole load and predict path without the 160 MB download. CI's
docker job uses it to smoke-test the image.

    python scripts/random_weights.py /tmp/random.pth
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # importable from any directory

import torch  # noqa: E402

from app.model import CLASS_NAMES, _resolve_factory, model_name  # noqa: E402


def main(out: str) -> None:
    torch.manual_seed(0)
    factory = _resolve_factory(model_name())
    model = factory(weights=None, weights_backbone=None, num_classes=len(CLASS_NAMES))
    torch.save(model.state_dict(), out)
    print(f"{model_name()} with random weights, {len(CLASS_NAMES)} classes -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
