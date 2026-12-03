"""Writing generated images (PROJE_GUNLUGU 12.19).

torchvision.utils.save_image(x, "a.jpg") saves with PIL's default JPEG quality 75, while the real crops are PIL
quality 95 (4:2:0). save_jpeg uses the identical uint8 conversion as save_image, so quality=75 reproduces save_image
byte for byte and quality=95 matches the real crops' format.
"""

import torch
from PIL import Image


def save_jpeg(img01, path, quality):
    """img01: (3, H, W) float tensor in [0, 1]."""
    arr = img01.detach().mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to("cpu", torch.uint8).numpy()
    Image.fromarray(arr).save(path, quality=int(quality))
