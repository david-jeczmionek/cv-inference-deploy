"""Send one image to a running API and draw what came back.

    python examples/example_prediction.py photo.jpg                       # API on localhost:8080
    python examples/example_prediction.py photo.jpg --url http://host:8080 --api-key "$API_KEY"
    python examples/example_prediction.py photo.jpg --out docs/images/example_prediction.png

The figure has three panels: the input, the returned class mask (Pascal VOC colours) and the mask
over the input, with the class histogram from the JSON response as the legend. Only Pillow and the
standard library are needed, so it runs from the API's own virtual environment.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import urllib.request
import uuid
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def post_image(url: str, path: Path, api_key: str | None) -> dict:
    """POST the image to ``/predict`` (multipart, mask included) and return the parsed JSON.

    Multipart is built by hand so the script needs only the standard library.
    """
    boundary = uuid.uuid4().hex
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    )
    body = head.encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/predict?include_mask=true",
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    if api_key:
        req.add_header("X-API-Key", api_key)
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)


def font(size: int) -> ImageFont.ImageFont:
    """First available TrueType font at ``size`` points, else Pillow's built-in font."""
    for name in ("DejaVuSans.ttf", "Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def figure(image: Image.Image, result: dict) -> Image.Image:
    """Compose input, returned mask and overlay side by side, with a class-share legend."""
    mask_p = Image.open(io.BytesIO(base64.b64decode(result["mask_png_base64"])))
    size = (result["width"], result["height"])
    image = image.convert("RGB").resize(size)
    mask_rgb = mask_p.convert("RGB")
    # Class 0 is the background: it keeps the original pixels in the composite.
    background = Image.eval(mask_p, lambda v: 255 if v == 0 else 0).convert("L")
    overlay = Image.composite(image, Image.blend(image, mask_rgb, 0.55), background)

    w, h = size
    pad, title_h, legend_w = 16, 40, 260
    canvas = Image.new("RGB", (3 * w + 4 * pad + legend_w, h + title_h + 2 * pad), "white")
    draw = ImageDraw.Draw(canvas)
    f_title, f_text = font(22), font(18)
    for i, (panel, title) in enumerate(
        [(image, "input"), (mask_rgb, "returned mask"), (overlay, "mask over input")]
    ):
        x = pad + i * (w + pad)
        canvas.paste(panel, (x, title_h + pad))
        draw.text((x, pad), title, fill="black", font=f_title)

    palette = mask_p.getpalette()
    names = list(result["class_histogram"].items())
    x0, y = 3 * (w + pad) + 2 * pad, title_h + pad
    draw.text((x0, pad), "share of pixels", fill="black", font=f_title)
    # The API lists classes in ascending class index, the order of the sorted mask values.
    present = [i for i, n in enumerate(mask_p.histogram()) if n]
    for (name, share), idx in zip(names, present, strict=False):
        rgb = tuple(palette[3 * idx : 3 * idx + 3])
        draw.rectangle([x0, y + 3, x0 + 18, y + 21], fill=rgb, outline="black")
        draw.text((x0 + 28, y), f"{name}: {100 * share:.1f}%", fill="black", font=f_text)
        y += 28
    return canvas


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("image", type=Path)
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--out", type=Path, default=Path("example_prediction.png"))
    a = ap.parse_args()
    result = post_image(a.url, a.image, a.api_key)
    # The API applies the EXIF orientation before inference; do the same so a phone photo's
    # input panel lines up with the returned mask.
    figure(ImageOps.exif_transpose(Image.open(a.image)), result).save(a.out)
    print(json.dumps({k: v for k, v in result.items() if k != "mask_png_base64"}, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
