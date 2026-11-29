# -*- coding: utf-8 -*-
"""
SHIELD 3: Explainable AI (XAI) & Hierarchical LayerCAM Alignment Suite (processed_v5)
======================================================================================
Evaluates ResNet-18 v2.5 Hierarchical LayerCAM (Layer 3 [32x32] + Layer 4 [16x16])
spatial grounding against image-matched Mask R-CNN segmentation masks across ALL 4 models:
  - CycleGAN v2 (Ep 10), CUT GAN (Ep 170), LDM v12 (Ep 300), LDM v16 Stage 2 (Ep 150 Step 5)
"""

import argparse
import csv
import json
import os
import shutil
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

current_file = os.path.abspath(__file__)
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from models.classifier.classifier import Classifier

MODELS = ["cyclegan", "cut", "ldm_v12", "ldm_v16"]
MODEL_LABELS = {
    "cyclegan": "CycleGAN v2",
    "cut": "CUT GAN",
    "ldm_v12": "LDM v12",
    "ldm_v16": "LDM v16 Stage 2",
}
MODEL_COLORS = {
    "cyclegan": "#f59e0b",
    "cut": "#8b5cf6",
    "ldm_v12": "#06b6d4",
    "ldm_v16": "#10b981",
}
VALID_EXTS = (".jpg", ".jpeg", ".png")


def _load_mask_dict(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing Mask R-CNN cache: {path}. Run mrcnn_mask_extractor.py --target all first."
        )
    loaded = np.load(path, allow_pickle=True)
    return loaded.item() if (hasattr(loaded, "shape") and loaded.ndim == 0) else dict(loaded)


class HierarchicalLayerCAM:
    """Element-wise positive-gradient LayerCAM fusing Layer 3 (32x32) and Layer 4 (16x16)."""

    def __init__(self, model):
        self.model = model
        self.gradients = {}
        self.activations = {}
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def get_hook(name):
            def forward_hook(module, inp, output):
                self.activations[name] = output.detach()

            def backward_hook(module, grad_input, grad_output):
                self.gradients[name] = grad_output[0].detach()

            return forward_hook, backward_hook

        for name, module in [("layer3", self.model.model.layer3), ("layer4", self.model.model.layer4)]:
            f_hook, b_hook = get_hook(name)
            self.hooks.append(module.register_forward_hook(f_hook))
            self.hooks.append(module.register_full_backward_hook(b_hook))

    def generate_cam(self, input_tensor, target_class=None):
        self.model.eval()
        self.model.zero_grad()

        logits = self.model(input_tensor)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        score = logits[0, target_class]
        score.backward()

        cam_maps = []
        for name in ["layer3", "layer4"]:
            acts = self.activations[name][0]
            grads = self.gradients[name][0]
            cam = F.relu(torch.sum(F.relu(grads) * acts, dim=0)).cpu().numpy()
            c_min, c_max = float(np.min(cam)), float(np.max(cam))
            cam = (cam - c_min) / (c_max - c_min) if c_max > c_min else np.zeros_like(cam)
            cam_maps.append(cv2.resize(cam, (512, 512), interpolation=cv2.INTER_LINEAR))

        fused = 0.5 * cam_maps[0] + 0.5 * cam_maps[1]
        f_min, f_max = float(np.min(fused)), float(np.max(fused))
        if f_max > f_min:
            fused = (fused - f_min) / (f_max - f_min)

        probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]
        return fused, probs

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()


def compute_alignment_metrics(cam_map: np.ndarray, gt_mask: np.ndarray) -> dict:
    gt_bool = np.asarray(gt_mask) > 0
    if not np.any(gt_bool):
        return {"has_mask": 0, "pointing_hit": 0, "bbox_iou": 0.0, "mask_iou": 0.0, "in_cell_energy": 0.0}

    peak_y, peak_x = np.unravel_index(np.argmax(cam_map), cam_map.shape)
    pointing_hit = 1 if gt_bool[peak_y, peak_x] else 0

    total_energy = float(np.sum(cam_map))
    cell_energy = float(np.sum(cam_map[gt_bool]))
    in_cell_energy = (cell_energy / (total_energy + 1e-8)) * 100.0

    cam_uint8 = (cam_map * 255).astype(np.uint8)
    otsu_thresh, _ = cv2.threshold(cam_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cam_salient = cam_uint8 >= otsu_thresh

    inter = int(np.logical_and(cam_salient, gt_bool).sum())
    union = int(np.logical_or(cam_salient, gt_bool).sum())
    mask_iou = (float(inter) / float(union) * 100.0) if union > 0 else 0.0

    ys, xs = np.where(gt_bool)
    gt_bbox = [int(np.min(xs)), int(np.min(ys)), int(np.max(xs)), int(np.max(ys))]
    cam_y, cam_x = np.where(cam_salient)
    if len(cam_y) > 0:
        cam_bbox = [int(np.min(cam_x)), int(np.min(cam_y)), int(np.max(cam_x)), int(np.max(cam_y))]
        ixA = max(gt_bbox[0], cam_bbox[0])
        iyA = max(gt_bbox[1], cam_bbox[1])
        ixB = min(gt_bbox[2], cam_bbox[2])
        iyB = min(gt_bbox[3], cam_bbox[3])
        inter_box = max(0, ixB - ixA) * max(0, iyB - iyA)
        gt_area = (gt_bbox[2] - gt_bbox[0]) * (gt_bbox[3] - gt_bbox[1])
        cam_area = (cam_bbox[2] - cam_bbox[0]) * (cam_bbox[3] - cam_bbox[1])
        bbox_union = gt_area + cam_area - inter_box
        bbox_iou = (float(inter_box) / float(bbox_union) * 100.0) if bbox_union > 0 else 0.0
    else:
        bbox_iou = 0.0

    return {
        "has_mask": 1,
        "pointing_hit": pointing_hit,
        "bbox_iou": round(bbox_iou, 2),
        "mask_iou": round(mask_iou, 2),
        "in_cell_energy": round(in_cell_energy, 2),
    }


def create_composite_overlay(img_base, diff_norm, cam_norm):
    """Creates RGB overlay combining physical deformation (G) and LayerCAM attention (R)."""
    overlay = img_base.copy().astype(float)
    overlay[..., 1] = np.clip(overlay[..., 1] * (1.0 - 0.7 * diff_norm) + 255.0 * 0.7 * diff_norm, 0, 255)
    overlay[..., 0] = np.clip(overlay[..., 0] * (1.0 - 0.7 * cam_norm) + 255.0 * 0.7 * cam_norm, 0, 255)
    return overlay.astype(np.uint8)


def _summarize_records(recs: list) -> dict:
    masked = [r for r in recs if r["has_mask"] == 1]
    out = {
        "n_total": len(recs),
        "n_masked": len(masked),
        "acc_pct": float(np.mean([r["success"] for r in recs]) * 100.0) if recs else 0.0,
        "mean_conf_pct": float(np.mean([r["target_confidence_pct"] for r in recs])) if recs else 0.0,
    }
    if masked:
        out["pointing_hit_pct"] = float(np.mean([r["pointing_hit"] for r in masked]) * 100.0)
        out["bbox_iou_mean"] = float(np.mean([r["bbox_iou"] for r in masked]))
        out["mask_iou_mean"] = float(np.mean([r["mask_iou"] for r in masked]))
        out["in_cell_energy_mean"] = float(np.mean([r["in_cell_energy_pct"] for r in masked]))
    else:
        out["pointing_hit_pct"] = 0.0
        out["bbox_iou_mean"] = 0.0
        out["mask_iou_mean"] = 0.0
        out["in_cell_energy_mean"] = 0.0
    return out


def evaluate_model(model_key: str, base_dir: str, results_dir: str, layercam, transform, device: str):
    scratch_dir = os.path.join(base_dir, "scratch")
    spec_dirs = {
        "cyclegan": (
            os.path.join(base_dir, "results", "generated", "cyclegan_seed_sweep", "seed_2026", "aging"),
            os.path.join(base_dir, "results", "generated", "cyclegan_seed_sweep", "seed_2026", "rejuv"),
        ),
        "cut": (
            os.path.join(base_dir, "results", "generated", "cut_seed_sweep", "seed_2026", "aging"),
            os.path.join(base_dir, "results", "generated", "cut_seed_sweep", "seed_2026", "rejuv"),
        ),
        "ldm_v12": (
            os.path.join(base_dir, "results", "generated", "seed_sweep", "seed_2026", "aging"),
            os.path.join(base_dir, "results", "generated", "seed_sweep", "seed_2026", "rejuv"),
        ),
        "ldm_v16": (
            os.path.join(
                base_dir, "results", "v16_stage2_evaluation", "epoch_150_clean_seed2026", "aging_trajectory", "gen_step5"
            ),
            os.path.join(
                base_dir, "results", "v16_stage2_evaluation", "epoch_150_clean_seed2026", "rejuvenation_trajectory", "gen_step5"
            ),
        ),
    }
    aging_dir, reju_dir = spec_dirs[model_key]
    mask_aging = _load_mask_dict(os.path.join(scratch_dir, f"mrcnn_masks_v5_{model_key}_aging.npy"))
    mask_reju = _load_mask_dict(os.path.join(scratch_dir, f"mrcnn_masks_v5_{model_key}_rejuv.npy"))

    print(f"\n--- Shield 3 Hierarchical LayerCAM: {MODEL_LABELS[model_key]} ---", flush=True)
    records = []
    for task_name, out_dir, masks_dict, target_cls, label_name in (
        ("aging", aging_dir, mask_aging, 0, "Senescent"),
        ("rejuvenation", reju_dir, mask_reju, 1, "Young"),
    ):
        files = sorted([f for f in os.listdir(out_dir) if f.lower().endswith(VALID_EXTS)])
        for idx, fname in enumerate(files):
            pil_img = Image.open(os.path.join(out_dir, fname)).convert("RGB")
            tensor_img = transform(pil_img).unsqueeze(0).to(device)
            cam_map, probs = layercam.generate_cam(tensor_img, target_class=target_cls)
            gt_mask = masks_dict.get(fname, np.zeros((512, 512), dtype=bool))
            metrics = compute_alignment_metrics(cam_map, gt_mask)

            pred_cls = int(np.argmax(probs))
            pred_label = "Senescent" if pred_cls == 0 else "Young"
            records.append({
                "task": task_name,
                "filename": fname,
                "target_class": label_name,
                "predicted_class": pred_label,
                "target_confidence_pct": round(float(probs[target_cls] * 100.0), 2),
                "success": 1 if pred_cls == target_cls else 0,
                "has_mask": metrics["has_mask"],
                "pointing_hit": metrics["pointing_hit"],
                "bbox_iou": metrics["bbox_iou"],
                "mask_iou": metrics["mask_iou"],
                "in_cell_energy_pct": metrics["in_cell_energy"],
            })
            if (idx + 1) % 150 == 0 or (idx + 1) == len(files):
                print(f"    [{task_name}] {idx + 1}/{len(files)}", flush=True)

    csv_path = os.path.join(results_dir, f"full_test_{model_key}_layercam_alignment.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"[OK] Saved CSV -> {csv_path}")

    summary = {
        "label": MODEL_LABELS[model_key],
        "overall": _summarize_records(records),
        "aging": _summarize_records([r for r in records if r["task"] == "aging"]),
        "rejuvenation": _summarize_records([r for r in records if r["task"] == "rejuvenation"]),
    }
    ov = summary["overall"]
    print(
        f"  [{MODEL_LABELS[model_key]}] ACC={ov['acc_pct']:.2f}% | "
        f"PointingHit={ov['pointing_hit_pct']:.2f}% | BBoxIoU={ov['bbox_iou_mean']:.2f}% | "
        f"MaskIoU={ov['mask_iou_mean']:.2f}% | InCellEnergy={ov['in_cell_energy_mean']:.2f}% "
        f"(masked {ov['n_masked']}/{ov['n_total']})"
    )
    return summary, records


def main():
    parser = argparse.ArgumentParser(description="Shield 3: Hierarchical LayerCAM Suite (processed_v5)")
    parser.add_argument("--target", choices=MODELS + ["all"], default="all")
    args = parser.parse_args()

    results_dir = os.path.join(root_dir, "results", "morphological_validation")
    artifact_dir = os.environ.get("AGY_ARTIFACT_DIR")
    os.makedirs(results_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cls_ckpt = os.path.join(root_dir, "checkpoints", "classifier", "classifier_v2_5_resnet.pth")
    classifier = Classifier(output_size=2).to(device)
    classifier.load_state_dict(torch.load(cls_ckpt, map_location=device, weights_only=True))
    classifier.eval()
    layercam = HierarchicalLayerCAM(classifier)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    selected = MODELS if args.target == "all" else [args.target]
    all_summaries = {}
    all_records = {}
    for m in selected:
        summ, recs = evaluate_model(m, root_dir, results_dir, layercam, transform, device)
        all_summaries[m] = summ
        all_records[m] = recs

    layercam.remove_hooks()

    if args.target == "all":
        json_path = os.path.join(results_dir, "shield3_summary.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"models": all_summaries}, f, indent=2)

        rep_lines = [
            "=" * 95,
            "SHIELD 3 EXPLAINABLE AI REPORT: HIERARCHICAL LAYERCAM ALIGNMENT (processed_v5/test, Seed 2026)",
            "=" * 95,
        ]
        for m in MODELS:
            s = all_summaries[m]
            ov, ag, rj = s["overall"], s["aging"], s["rejuvenation"]
            rep_lines.append(f"\n[{MODEL_LABELS[m]}]")
            rep_lines.append(
                f"  OVERALL (N={ov['n_total']}, masked={ov['n_masked']}): ACC={ov['acc_pct']:.2f}% | "
                f"PointingHit={ov['pointing_hit_pct']:.2f}% | BBoxIoU={ov['bbox_iou_mean']:.2f}% | "
                f"MaskIoU={ov['mask_iou_mean']:.2f}% | InCellEnergy={ov['in_cell_energy_mean']:.2f}%"
            )
            rep_lines.append(
                f"  AGING   (N={ag['n_total']}, masked={ag['n_masked']}): ACC={ag['acc_pct']:.2f}% | "
                f"PointingHit={ag['pointing_hit_pct']:.2f}% | MaskIoU={ag['mask_iou_mean']:.2f}% | Energy={ag['in_cell_energy_mean']:.2f}%"
            )
            rep_lines.append(
                f"  REJUV   (N={rj['n_total']}, masked={rj['n_masked']}): ACC={rj['acc_pct']:.2f}% | "
                f"PointingHit={rj['pointing_hit_pct']:.2f}% | MaskIoU={rj['mask_iou_mean']:.2f}% | Energy={rj['in_cell_energy_mean']:.2f}%"
            )
        rep_path = os.path.join(results_dir, "layercam_statistical_report.txt")
        with open(rep_path, "w", encoding="utf-8") as f:
            f.write("\n".join(rep_lines) + "\n")
        print(f"[OK] Saved Report -> {rep_path}")
        print(f"[OK] Saved JSON   -> {json_path}")

        # Comparative Violin Figure
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=300)
        labels = [MODEL_LABELS[m].replace(" Stage 2", "\nStage 2") for m in MODELS]
        cols = [MODEL_COLORS[m] for m in MODELS]

        for ax, metric, title, ylabel in (
            (axes[0], "in_cell_energy_pct", "A) In-Cell Attention Energy Specificity", "In-Cell Energy (%)"),
            (axes[1], "mask_iou", "B) Otsu CAM vs Mask R-CNN IoU", "Mask IoU (%)"),
            (axes[2], "bbox_iou", "C) Cellular Bounding Box IoU", "BBox IoU (%)"),
        ):
            data = [
                np.array([r[metric] for r in all_records[m] if r["has_mask"] == 1], dtype=np.float64)
                for m in MODELS
            ]
            vp = ax.violinplot(data, showmeans=False, showmedians=True)
            for pc, c in zip(vp["bodies"], cols):
                pc.set_facecolor(c)
                pc.set_alpha(0.65)
            ax.set_xticks(range(1, len(labels) + 1))
            ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
            ax.set_ylabel(ylabel, fontweight="bold")
            ax.set_title(title, fontweight="bold")

        plt.suptitle(
            "Shield 3: 4-Model Hierarchical LayerCAM Spatial Grounding (processed_v5/test, Seed 2026)",
            fontsize=14,
            fontweight="bold",
            y=1.01,
        )
        out_fig = os.path.join(results_dir, "figure_full_population_layercam_violin.png")
        plt.savefig(out_fig, bbox_inches="tight", dpi=300)
        plt.close()
        if artifact_dir and os.path.exists(artifact_dir):
            shutil.copy2(out_fig, os.path.join(artifact_dir, "figure_full_population_layercam_violin.png"))
        print(f"[OK] Generated -> {out_fig}")

    print("\n[FINISHED] Shield 3 evaluation complete!")


if __name__ == "__main__":
    main()
