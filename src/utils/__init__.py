"""Shared utility helpers for the cell-aging-rejuvenation pipeline."""

import os


def resolve_mrcnn_weights(root_dir: str, cli_path: str = None) -> str:
    """Resolve Mask R-CNN weight path from CLI arg, env var, checkpoints/, or local fallback."""
    candidates = []
    if cli_path:
        candidates.append(cli_path)
    env_path = os.environ.get("MRCNN_WEIGHTS_PATH")
    if env_path:
        candidates.append(env_path)
    candidates.append(os.path.join(root_dir, "checkpoints", "mrcnn", "mask_rcnn_object_0800.h5"))
    candidates.append(os.path.join(root_dir, "fatma hoca", "mask_rcnn_object_0800.h5"))

    for path in candidates:
        if path and os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Mask R-CNN weights (`mask_rcnn_object_0800.h5`) not found. "
        "Pass `--weights`, set `MRCNN_WEIGHTS_PATH`, or place them under `checkpoints/mrcnn/`."
    )
