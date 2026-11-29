# -*- coding: utf-8 -*-
"""
MASK R-CNN SINGLE-CELL SEGMENTATION EXTRACTOR (processed_v5)
============================================================
Extracts single-cell binary segmentation masks (.npy) for:
  - Test inputs (`data/processed_v5/test/{young,senescent}`)
  - CycleGAN v2 Ep 10 (Seed 2026)
  - CUT GAN Ep 170 (Seed 2026)
  - LDM v12 Ep 300 (Seed 2026)
  - LDM v16 Stage 2 Ep 150 Step 5 (Seed 2026)

Usage (run inside venv_mrcnn):
  .\venv_mrcnn\Scripts\python.exe -u src/evaluation/mrcnn_mask_extractor.py --target all
"""

import argparse
import os
import sys
import time

os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
from PIL import Image

VALID_EXTS = (".jpg", ".jpeg", ".png")

current_file = os.path.abspath(__file__)
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.utils import resolve_mrcnn_weights


def _enable_windows_cuda_dlls():
    base_site = os.path.join(os.path.dirname(sys.executable), "..", "Lib", "site-packages")
    nvidia_dir = os.path.abspath(os.path.join(base_site, "nvidia"))
    if os.path.exists(nvidia_dir):
        for root, _, files in os.walk(nvidia_dir):
            if any(f.endswith(".dll") for f in files):
                try:
                    os.add_dll_directory(root)
                    os.environ["PATH"] = root + ";" + os.environ["PATH"]
                except Exception:
                    pass

    cuda11_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin"
    if os.path.exists(cuda11_bin):
        try:
            os.add_dll_directory(cuda11_bin)
            os.environ["PATH"] = cuda11_bin + ";" + os.environ["PATH"]
        except Exception:
            pass


def _load_mask_dict(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    loaded = np.load(path, allow_pickle=True)
    return loaded.item() if (hasattr(loaded, "shape") and loaded.ndim == 0) else dict(loaded)


def load_mrcnn_model(weights_path: str):
    _enable_windows_cuda_dlls()
    import keras.engine.saving as saving
    import keras.saving.hdf5_format as hdf5_format
    import tensorflow as tf
    from mrcnn import model as modellib
    from mrcnn.config import Config

    class LayerListWrapper:
        def __init__(self, layers):
            self.layers = list(layers)
            self._trainable_weights = []
            self._non_trainable_weights = []

        def _flatten_layers(self, recursive=True, include_self=True):
            return self.layers

    def patched_load_by_name(f, layers, skip_mismatch=True):
        hdf5_format.load_weights_from_hdf5_group_by_name(
            f, LayerListWrapper(layers), skip_mismatch=skip_mismatch
        )

    saving.load_weights_from_hdf5_group_by_name = patched_load_by_name

    class InferenceConfig(Config):
        NAME = "object"
        GPU_COUNT = 1
        IMAGES_PER_GPU = 1
        NUM_CLASSES = 1 + 2
        DETECTION_MIN_CONFIDENCE = 0.5

    gpus = tf.config.list_physical_devices("GPU")
    print(f"[*] TensorFlow {tf.__version__} GPU Devices: {gpus}", flush=True)
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

    model = modellib.MaskRCNN(
        mode="inference", config=InferenceConfig(), model_dir=os.path.dirname(weights_path)
    )
    model.load_weights(weights_path, by_name=True)
    print(f"[*] Loaded Mask R-CNN weights from {weights_path}", flush=True)
    return model


def extract_masks_for_dataset(model, img_dir: str, save_path: str, force: bool = False):
    print(f"\n[*] Processing directory: {img_dir}", flush=True)
    files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(VALID_EXTS)])
    total_n = len(files)
    masks_dict = {} if force else _load_mask_dict(save_path)
    missing = [f for f in files if f not in masks_dict]
    print(f"    Total: {total_n} | Cached: {len(masks_dict)} | Remaining: {len(missing)}", flush=True)

    if not missing:
        return masks_dict

    start_time = time.time()
    processed = 0
    for fname in missing:
        p_img = os.path.join(img_dir, fname)
        img_np = np.array(Image.open(p_img).convert("RGB"))
        results = model.detect([img_np], verbose=0)[0]
        masks = results["masks"]

        if masks.shape[-1] > 0:
            masks_dict[fname] = np.sum(masks, axis=-1) > 0
        else:
            masks_dict[fname] = np.zeros(img_np.shape[:2], dtype=bool)

        processed += 1
        if processed % 50 == 0 or processed == len(missing):
            elapsed = time.time() - start_time
            rate = processed / max(1e-3, elapsed)
            eta = (len(missing) - processed) / max(1e-3, rate)
            print(
                f"    [{processed}/{len(missing)}] ({rate:.2f} img/s, ETA: {eta:.0f}s)",
                flush=True,
            )
            np.save(save_path, masks_dict)

    np.save(save_path, masks_dict)
    non_empty = sum(1 for k in files if np.any(masks_dict.get(k, False)))
    print(f"[OK] Saved {len(files)} masks ({non_empty}/{total_n} non-empty) -> {save_path}", flush=True)
    return masks_dict


def get_target_specs(base_dir: str, scratch_dir: str):
    return {
        "input": [
            (
                os.path.join(base_dir, "data", "processed_v5", "test", "young"),
                os.path.join(scratch_dir, "mrcnn_masks_v5_input_young.npy"),
            ),
            (
                os.path.join(base_dir, "data", "processed_v5", "test", "senescent"),
                os.path.join(scratch_dir, "mrcnn_masks_v5_input_senescent.npy"),
            ),
        ],
        "cyclegan": [
            (
                os.path.join(base_dir, "results", "generated", "cyclegan_seed_sweep", "seed_2026", "aging"),
                os.path.join(scratch_dir, "mrcnn_masks_v5_cyclegan_aging.npy"),
            ),
            (
                os.path.join(base_dir, "results", "generated", "cyclegan_seed_sweep", "seed_2026", "rejuv"),
                os.path.join(scratch_dir, "mrcnn_masks_v5_cyclegan_rejuv.npy"),
            ),
        ],
        "cut": [
            (
                os.path.join(base_dir, "results", "generated", "cut_seed_sweep", "seed_2026", "aging"),
                os.path.join(scratch_dir, "mrcnn_masks_v5_cut_aging.npy"),
            ),
            (
                os.path.join(base_dir, "results", "generated", "cut_seed_sweep", "seed_2026", "rejuv"),
                os.path.join(scratch_dir, "mrcnn_masks_v5_cut_rejuv.npy"),
            ),
        ],
        "ldm_v12": [
            (
                os.path.join(base_dir, "results", "generated", "seed_sweep", "seed_2026", "aging"),
                os.path.join(scratch_dir, "mrcnn_masks_v5_ldm_v12_aging.npy"),
            ),
            (
                os.path.join(base_dir, "results", "generated", "seed_sweep", "seed_2026", "rejuv"),
                os.path.join(scratch_dir, "mrcnn_masks_v5_ldm_v12_rejuv.npy"),
            ),
        ],
        "ldm_v16": [
            (
                os.path.join(
                    base_dir, "results", "v16_stage2_evaluation", "epoch_150_clean_seed2026", "aging_trajectory", "gen_step5"
                ),
                os.path.join(scratch_dir, "mrcnn_masks_v5_ldm_v16_aging.npy"),
            ),
            (
                os.path.join(
                    base_dir, "results", "v16_stage2_evaluation", "epoch_150_clean_seed2026", "rejuvenation_trajectory", "gen_step5"
                ),
                os.path.join(scratch_dir, "mrcnn_masks_v5_ldm_v16_rejuv.npy"),
            ),
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Mask R-CNN Single-Cell Mask Extractor (processed_v5)")
    parser.add_argument(
        "--target",
        choices=["input", "cyclegan", "cut", "ldm_v12", "ldm_v16", "all"],
        default="all",
        help="Target dataset(s) to extract",
    )
    parser.add_argument("--force", action="store_true", help="Re-extract masks even if already cached")
    parser.add_argument("--weights", default=None, help="Optional path to Mask R-CNN weights (.h5)")
    args = parser.parse_args()

    weights_path = resolve_mrcnn_weights(root_dir, args.weights)
    scratch_dir = os.path.join(root_dir, "scratch")
    os.makedirs(scratch_dir, exist_ok=True)

    specs_map = get_target_specs(root_dir, scratch_dir)
    selected_keys = list(specs_map.keys()) if args.target == "all" else [args.target]
    jobs = [job for k in selected_keys for job in specs_map[k]]

    needs_model = False
    for img_dir, save_path in jobs:
        if not os.path.isdir(img_dir):
            raise FileNotFoundError(f"Expected image directory not found: {img_dir}")
        files = [f for f in os.listdir(img_dir) if f.lower().endswith(VALID_EXTS)]
        cached = {} if args.force else _load_mask_dict(save_path)
        if any(f not in cached for f in files):
            needs_model = True
            break

    if not needs_model:
        print("[OK] All requested processed_v5 Mask R-CNN caches already complete!")
        return

    print("[*] Loading Mask R-CNN weights...", flush=True)
    model = load_mrcnn_model(weights_path)
    for img_dir, save_path in jobs:
        extract_masks_for_dataset(model, img_dir, save_path, force=args.force)

    print("\n[FINISHED] processed_v5 Mask R-CNN extraction complete!", flush=True)


if __name__ == "__main__":
    main()
