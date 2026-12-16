"""Pydantic response models for the API."""

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Liveness: the process is up. Always 200 while the server answers."""

    status: str = "ok"


class ReadyResponse(BaseModel):
    """Readiness: whether the model is loaded and traffic can be served."""

    model_config = ConfigDict(protected_namespaces=())  # allow "model_*" field names

    ready: bool
    model_loaded: bool
    detail: str | None = None


class ModelInfoResponse(BaseModel):
    # Static description of the served model and its label set.
    # Plain comment, not a docstring, which would appear in the OpenAPI schema.
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    loaded: bool
    device: str | None = None
    num_classes: int
    classes: list[str]
    max_image_side: int


class PredictResponse(BaseModel):
    # Segmentation result for one image.
    # Plain comment, not a docstring, which would appear in the OpenAPI schema.
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    width: int = Field(
        description="Width of the image as processed (after EXIF orientation and any downscaling)"
    )
    height: int = Field(
        description="Height of the image as processed (after EXIF orientation and any downscaling)"
    )
    class_histogram: dict[str, float] = Field(
        description=(
            "Fraction of pixels assigned to each detected class, rounded to 4 decimal places"
        )
    )
    mask_png_base64: str | None = Field(
        default=None,
        description="Palettised PNG of the per-pixel class map, base64-encoded. "
        "Present only when include_mask=true.",
    )
    inference_ms: float = Field(
        description="Server-side time for preprocessing, the forward pass and "
        "postprocessing (histogram, optional mask PNG), in milliseconds. "
        "Excludes the one-off model load on the first request and the wait for a "
        "free inference slot."
    )


class ErrorResponse(BaseModel):
    # Body of every 4xx/5xx response.
    # Plain comment, not a docstring, which would appear in the OpenAPI schema.
    detail: str
