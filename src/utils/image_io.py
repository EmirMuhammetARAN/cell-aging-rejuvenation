"""Writing generated images (PROJE_GUNLUGU 12.19, 12.26).

torchvision.utils.save_image(x, "a.jpg") saves with PIL's default JPEG quality 75, while the real crops are PIL
quality 95 (4:2:0). save_jpeg uses the identical uint8 conversion as save_image, so quality=75 reproduces save_image
byte for byte and quality=95 matches the real crops' format. Every generated image of the final round is written with
save_jpeg(..., benchmark_config.OUTPUT_JPEG_QUALITY) (user decision, 4 Dec 2026: quality 95 everywhere).

jpeg_quality_matches() tells whether a JPEG was written with PIL's quantization tables for a given quality, so stale
outputs in the old format (q75) are never silently reused by resumable scripts.
"""

import io
import os

import torch
from PIL import Image

_REF_QT = {}


def save_jpeg(img01, path, quality):
    """img01: (3, H, W) float tensor in [0, 1]."""
    arr = img01.detach().mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to("cpu", torch.uint8).numpy()
    Image.fromarray(arr).save(path, quality=int(quality))


def _ref_tables(quality):
    q = int(quality)
    if q not in _REF_QT:
        buf = io.BytesIO()
        Image.new("RGB", (16, 16)).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        with Image.open(buf) as im:
            _REF_QT[q] = {k: list(v) for k, v in im.quantization.items()}
    return _REF_QT[q]


def jpeg_quality_matches(path, quality):
    """True if `path` is a JPEG whose quantization tables are PIL's tables for `quality`."""
    try:
        with Image.open(path) as im:
            qt = getattr(im, "quantization", None)
            return bool(qt) and {k: list(v) for k, v in qt.items()} == _ref_tables(quality)
    except OSError:
        return False


def stale(path, quality):
    """True if `path` must be (re)written: missing, or a JPEG in another format (e.g. an old q75 output)."""
    return not os.path.exists(path) or not jpeg_quality_matches(path, quality)
