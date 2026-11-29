"""Fixed-size single-cell cropper for bright-field MSC microscopy images."""

import os
from PIL import Image


class Cropper:
    """Extract fixed 512x512 crops centered on each annotated cell polygon."""

    def __init__(self, raw_path: str, processed_path: str, crop_size: int = 512, edge_padding: int = 10):
        self.raw_path = raw_path
        self.processed_path = processed_path
        self.crop_size = crop_size
        self.edge_padding = edge_padding
        os.makedirs(os.path.join(self.processed_path, "young"), exist_ok=True)
        os.makedirs(os.path.join(self.processed_path, "senescent"), exist_ok=True)

    def _get_dynamic_crop_size(self, points_x, points_y):
        cell_w = max(points_x) - min(points_x)
        cell_h = max(points_y) - min(points_y)
        cell_size = max(cell_w, cell_h)
        dynamic_crop = cell_size + (self.edge_padding * 2)
        return dynamic_crop, cell_size

    def crop(self, parsed_cells):
        counter = 0
        skipped = 0

        for cell in parsed_cells:
            filename = cell["filename"]
            points_x = list(cell["points_x"])
            points_y = list(cell["points_y"])
            label = cell["label"]

            img = Image.open(os.path.join(self.raw_path, filename))
            img_w, img_h = img.size

            mid_x = (max(points_x) + min(points_x)) // 2
            mid_y = (max(points_y) + min(points_y)) // 2

            crop_window = self.crop_size
            half = crop_window // 2

            if img_w < crop_window or img_h < crop_window:
                print(
                    f"  [WARN] Skipping {filename}: image smaller than crop window "
                    f"({img_w}x{img_h} < {crop_window}px)"
                )
                skipped += 1
                continue

            left = mid_x - half
            top = mid_y - half
            right = mid_x + half
            bottom = mid_y + half

            # Clamp window inside image bounds without zero-padding or resizing
            if left < 0:
                right -= left
                left = 0
            if top < 0:
                bottom -= top
                top = 0
            if right > img_w:
                left -= (right - img_w)
                right = img_w
            if bottom > img_h:
                top -= (bottom - img_h)
                bottom = img_h

            region = img.crop((left, top, right, bottom))
            save_path = os.path.join(
                self.processed_path,
                label,
                f"{os.path.splitext(filename)[0]}_{counter}.jpg",
            )
            region.save(save_path, quality=95)

            if counter % 100 == 0:
                print(f"  [{counter}] {filename} | fixed crop: {crop_window}px")
            counter += 1

        print(f"\nTotal cropped: {counter} saved, {skipped} skipped.")
