# -*- coding: utf-8 -*-
"""
Generate 6 Publication-Grade Panels for Shields 1, 2, and 3 (processed_v5)
--------------------------------------------------------------------------
Showcases flagship LDM v16 Stage 2 alongside baseline CycleGAN v2 Ep 10 on processed_v5/test:
  1. figure_shield1_morphometry_{best,worst}.png
  2. figure_shield2_texture_{best,worst}.png
  3. figure_shield3_layercam_{best,worst}.png
"""

import csv
import os
import shutil
import sys

os.environ["PYTHONIOENCODING"] = "utf-8"

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.filters.rank import entropy as rank_entropy
from skimage.morphology import disk
import torch
from torchvision import transforms

base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from models.classifier.classifier import Classifier
from src.evaluation.shield3_layercam import HierarchicalLayerCAM

results_dir = os.path.join(base_dir, "results", "morphological_validation")
artifact_dir = os.environ.get("AGY_ARTIFACT_DIR")
scratch_dir = os.path.join(base_dir, "scratch")


def _load_mask_dict(path: str) -> dict:
    loaded = np.load(path, allow_pickle=True)
    return loaded.item() if (hasattr(loaded, "shape") and loaded.ndim == 0) else dict(loaded)


y_in_dir = os.path.join(base_dir, "data", "processed_v5", "test", "young")
ag_v16_dir = os.path.join(base_dir, "results", "v16_stage2_evaluation", "epoch_150_clean_seed2026", "aging_trajectory", "gen_step5")
cg_ag_dir = os.path.join(base_dir, "results", "generated", "cyclegan_seed_sweep", "seed_2026", "aging")

s_in_dir = os.path.join(base_dir, "data", "processed_v5", "test", "senescent")
re_v16_dir = os.path.join(base_dir, "results", "v16_stage2_evaluation", "epoch_150_clean_seed2026", "rejuvenation_trajectory", "gen_step5")
cg_re_dir = os.path.join(base_dir, "results", "generated", "cyclegan_seed_sweep", "seed_2026", "rejuv")

gt_aging = _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_ldm_v16_aging.npy"))
gt_reju = _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_ldm_v16_rejuv.npy"))

with open(os.path.join(results_dir, "full_test_morphometrics.csv"), "r", encoding="utf-8") as f:
    morph_rows = list(csv.DictReader(f))
    morph_data = {(r["task"], r["filename"]): r for r in morph_rows}

with open(os.path.join(results_dir, "full_test_texture_metrics.csv"), "r", encoding="utf-8") as f:
    tex_rows = list(csv.DictReader(f))
    tex_data = {(r["task"], r["filename"]): r for r in tex_rows}

with open(os.path.join(results_dir, "full_test_ldm_v16_layercam_alignment.csv"), "r", encoding="utf-8") as f:
    cam_rows = list(csv.DictReader(f))
    cam_data = {(r["task"], r["filename"]): r for r in cam_rows}

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt_path = os.path.join(base_dir, "checkpoints", "classifier", "classifier_v2_5_resnet.pth")
classifier = Classifier(output_size=2).to(device)
classifier.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
classifier.eval()
layercam = HierarchicalLayerCAM(classifier)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def draw_contour(img, mask, color=(0, 255, 0), thickness=2):
    vis = img.copy()
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    if np.any(mask_u8):
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, color, thickness)
    return vis


def _pick_shield1_samples():
    ag_valid = [
        r for r in morph_rows
        if r["task"] == "aging" and float(r["input_area"]) > 1500 and float(r["ldm_v16_area"]) > 500
    ]
    rj_valid = [
        r for r in morph_rows
        if r["task"] == "rejuvenation" and float(r["input_area"]) > 1500 and float(r["ldm_v16_area"]) > 500
    ]
    ag_valid.sort(key=lambda r: float(r["ldm_v16_delta_area"]) + 5.0 * float(r["ldm_v16_cdi"]), reverse=True)
    rj_valid.sort(key=lambda r: -float(r["ldm_v16_delta_area"]) + 5.0 * float(r["ldm_v16_cdi"]), reverse=True)
    best = [("aging", r["filename"]) for r in ag_valid[:2]] + [("rejuvenation", r["filename"]) for r in rj_valid[:2]]
    worst = [("aging", r["filename"]) for r in ag_valid[-2:]] + [("rejuvenation", r["filename"]) for r in rj_valid[-2:]]
    return best, worst


def _pick_shield2_samples():
    ag_valid = [
        r for r in tex_rows
        if r["task"] == "aging" and float(r["in_entropy"]) > 0.0 and float(r["ldm_v16_entropy"]) > 0.0
    ]
    rj_valid = [
        r for r in tex_rows
        if r["task"] == "rejuvenation" and float(r["in_entropy"]) > 0.0 and float(r["ldm_v16_entropy"]) > 0.0
    ]
    # Rank by |delta_entropy| + |delta_contrast| magnitude for exemplars vs weakest shifts for worst
    ag_valid.sort(key=lambda r: abs(float(r["ldm_v16_delta_entropy"])) + 0.05 * abs(float(r["ldm_v16_delta_contrast"])), reverse=True)
    rj_valid.sort(key=lambda r: abs(float(r["ldm_v16_delta_entropy"])) + 0.05 * abs(float(r["ldm_v16_delta_contrast"])), reverse=True)
    best = [("aging", r["filename"]) for r in ag_valid[:2]] + [("rejuvenation", r["filename"]) for r in rj_valid[:2]]
    worst = [("aging", r["filename"]) for r in ag_valid[-2:]] + [("rejuvenation", r["filename"]) for r in rj_valid[-2:]]
    return best, worst


def _pick_shield3_samples():
    ag_valid = [r for r in cam_rows if r["task"] == "aging" and int(r["has_mask"]) == 1]
    rj_valid = [r for r in cam_rows if r["task"] == "rejuvenation" and int(r["has_mask"]) == 1]
    ag_valid.sort(
        key=lambda r: (int(r["success"]), int(r["pointing_hit"]), float(r["mask_iou"]) + 0.5 * float(r["in_cell_energy_pct"])),
        reverse=True,
    )
    rj_valid.sort(
        key=lambda r: (int(r["success"]), int(r["pointing_hit"]), float(r["mask_iou"]) + 0.5 * float(r["in_cell_energy_pct"])),
        reverse=True,
    )
    best = [("aging", r["filename"]) for r in ag_valid[:2]] + [("rejuvenation", r["filename"]) for r in rj_valid[:2]]
    worst = [("aging", r["filename"]) for r in ag_valid[-2:]] + [("rejuvenation", r["filename"]) for r in rj_valid[-2:]]
    return best, worst


def generate_shield1_panel(samples, title, out_name, is_best=True):
    fig = plt.figure(figsize=(20, 16.5), dpi=300)
    gs = gridspec.GridSpec(len(samples), 5, wspace=0.08, hspace=0.20)
    col_titles = [
        "Input Image\n(Control Baseline)",
        "CycleGAN v2 (Ep 10)\n(Surface Translation)",
        "LDM v16 Stage 2\n(Surface Translation)",
        "Physical Deformation\n(|LDM v16 - Input|)",
        "4-Model Morphometric\nComparison Card",
    ]

    for row_idx, (task, fname) in enumerate(samples):
        in_dir = y_in_dir if task == "aging" else s_in_dir
        cg_dir = cg_ag_dir if task == "aging" else cg_re_dir
        ldm_dir = ag_v16_dir if task == "aging" else re_v16_dir
        mask_dict = gt_aging if task == "aging" else gt_reju

        img_in = cv2.imread(os.path.join(in_dir, fname))[:, :, ::-1]
        img_cg = cv2.imread(os.path.join(cg_dir, fname))[:, :, ::-1]
        img_ldm = cv2.imread(os.path.join(ldm_dir, fname))[:, :, ::-1]
        m_ldm = mask_dict.get(fname, np.zeros(img_in.shape[:2], dtype=bool))

        rec = morph_data[(task, fname)]
        in_area = int(float(rec["input_area"]))
        cg_area = int(float(rec["cyclegan_area"]))
        cg_delta = float(rec["cyclegan_delta_area"])
        v16_area = int(float(rec["ldm_v16_area"]))
        v16_delta = float(rec["ldm_v16_delta_area"])
        v16_cdi = float(rec["ldm_v16_cdi"])
        cut_delta = float(rec["cut_delta_area"])
        v12_delta = float(rec["ldm_v12_delta_area"])

        diff = np.mean(np.abs(img_ldm.astype(float) - img_in.astype(float)), axis=-1)
        p99 = np.percentile(diff, 99.5)
        diff_clipped = np.clip(diff, 0, p99)
        diff_norm = (diff_clipped - diff_clipped.min()) / (diff_clipped.max() - diff_clipped.min() + 1e-8)

        ax0 = fig.add_subplot(gs[row_idx, 0])
        ax0.imshow(img_in)
        ax0.set_xticks([]); ax0.set_yticks([])
        if row_idx == 0:
            ax0.set_title(col_titles[0], fontsize=11, fontweight="bold", pad=10)
        ax0.set_ylabel(f"{task.title()}\n{fname[:22]}", fontsize=10, fontweight="bold")
        ax0.text(0.04, 0.06, f"Area: {in_area:,} px", transform=ax0.transAxes, color="yellow",
                 fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.72))

        ax1 = fig.add_subplot(gs[row_idx, 1])
        ax1.imshow(img_cg)
        ax1.set_xticks([]); ax1.set_yticks([])
        if row_idx == 0:
            ax1.set_title(col_titles[1], fontsize=11, fontweight="bold", pad=10)
        ax1.text(0.04, 0.06, f"Area: {cg_area:,} px\nΔ: {cg_delta:+.1f}%", transform=ax1.transAxes, color="white",
                 fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.72))

        ax2 = fig.add_subplot(gs[row_idx, 2])
        vis_ldm = draw_contour(img_ldm, m_ldm, color=(0, 255, 0) if is_best else (255, 0, 0), thickness=2)
        ax2.imshow(vis_ldm)
        ax2.set_xticks([]); ax2.set_yticks([])
        if row_idx == 0:
            ax2.set_title(col_titles[2], fontsize=11, fontweight="bold", pad=10)
        d_col = "#51cf66" if (task == "aging" and v16_delta > 0) or (task == "rejuvenation" and v16_delta < 0) else "#ff6b6b"
        ax2.text(0.04, 0.06, f"Area: {v16_area:,} px\nΔ: {v16_delta:+.1f}%", transform=ax2.transAxes, color=d_col,
                 fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.72))

        ax3 = fig.add_subplot(gs[row_idx, 3])
        ax3.imshow(diff_norm, cmap="inferno")
        ax3.set_xticks([]); ax3.set_yticks([])
        if row_idx == 0:
            ax3.set_title(col_titles[3], fontsize=11, fontweight="bold", pad=10)
        ax3.text(0.04, 0.06, f"CDI: {v16_cdi:.2f}x", transform=ax3.transAxes, color="white",
                 fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.72))

        ax4 = fig.add_subplot(gs[row_idx, 4])
        ax4.set_facecolor("#1e1e1e" if is_best else "#2b1a1a")
        ax4.set_xticks([]); ax4.set_yticks([])
        if row_idx == 0:
            ax4.set_title(col_titles[4], fontsize=11, fontweight="bold", pad=10)
        status_txt = "PHYSIOLOGICAL SHIFT" if is_best else "OUTLIER / WEAK SHIFT"
        status_col = "#4ade80" if is_best else "#f87171"
        summary_lines = [
            f"Direction:  {task.title()}",
            f"Input Area: {in_area:,} px",
            f"CycleGAN Δ: {cg_delta:+.1f}%",
            f"CUT GAN  Δ: {cut_delta:+.1f}%",
            f"LDM v12  Δ: {v12_delta:+.1f}%",
            f"LDM v16  Δ: {v16_delta:+.1f}% (CDI {v16_cdi:.2f}x)",
            f"Status: {status_txt}",
        ]
        y_pos = 0.87
        for line in summary_lines:
            c = status_col if "Status" in line else "white"
            fw = "bold" if ("Status" in line or "LDM v16" in line) else "normal"
            ax4.text(0.06, y_pos, line, color=c, fontsize=9.2, fontweight=fw, transform=ax4.transAxes)
            y_pos -= 0.125

    plt.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    out_path = os.path.join(results_dir, out_name)
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()
    if artifact_dir and os.path.exists(artifact_dir):
        shutil.copy2(out_path, os.path.join(artifact_dir, out_name))
    print(f"[OK] Saved Shield 1 Panel -> {out_path}")


def generate_shield2_panel(samples, title, out_name, is_best=True):
    fig = plt.figure(figsize=(20, 16.5), dpi=300)
    gs = gridspec.GridSpec(len(samples), 5, wspace=0.08, hspace=0.20)
    col_titles = [
        "Input RGB Cell\n(Cytoplasmic ROI)",
        "Input Entropy Map\n(Local Granularity H)",
        "LDM v16 Stage 2 RGB\n(Synthesized Cytoplasm)",
        "LDM v16 Entropy Map\n(Local Granularity H)",
        "4-Model Texture Summary\n(Entropy H & Contrast)",
    ]

    for row_idx, (task, fname) in enumerate(samples):
        in_dir = y_in_dir if task == "aging" else s_in_dir
        ldm_dir = ag_v16_dir if task == "aging" else re_v16_dir

        img_in = cv2.imread(os.path.join(in_dir, fname))[:, :, ::-1]
        img_ldm = cv2.imread(os.path.join(ldm_dir, fname))[:, :, ::-1]
        ent_in = rank_entropy(cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY), disk(5))
        ent_ldm = rank_entropy(cv2.cvtColor(img_ldm, cv2.COLOR_RGB2GRAY), disk(5))

        rec = tex_data[(task, fname)]
        h_in = float(rec["in_entropy"])
        h_v16 = float(rec["ldm_v16_entropy"])
        dh_v16 = float(rec["ldm_v16_delta_entropy"])
        c_in = float(rec["in_contrast"])
        c_v16 = float(rec["ldm_v16_contrast"])
        dh_cg = float(rec["cyclegan_delta_entropy"])
        dh_cut = float(rec["cut_delta_entropy"])
        dh_v12 = float(rec["ldm_v12_delta_entropy"])

        ax0 = fig.add_subplot(gs[row_idx, 0])
        ax0.imshow(img_in)
        ax0.set_xticks([]); ax0.set_yticks([])
        if row_idx == 0:
            ax0.set_title(col_titles[0], fontsize=11, fontweight="bold", pad=10)
        ax0.set_ylabel(f"{task.title()}\n{fname[:22]}", fontsize=10, fontweight="bold")
        ax0.text(0.04, 0.06, f"Global H: {h_in:.3f} bits", transform=ax0.transAxes, color="yellow",
                 fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.72))

        ax1 = fig.add_subplot(gs[row_idx, 1])
        ax1.imshow(ent_in, cmap="magma")
        ax1.set_xticks([]); ax1.set_yticks([])
        if row_idx == 0:
            ax1.set_title(col_titles[1], fontsize=11, fontweight="bold", pad=10)

        ax2 = fig.add_subplot(gs[row_idx, 2])
        ax2.imshow(img_ldm)
        ax2.set_xticks([]); ax2.set_yticks([])
        if row_idx == 0:
            ax2.set_title(col_titles[2], fontsize=11, fontweight="bold", pad=10)
        ax2.text(0.04, 0.06, f"Global H: {h_v16:.3f} bits", transform=ax2.transAxes, color="white",
                 fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.72))

        ax3 = fig.add_subplot(gs[row_idx, 3])
        ax3.imshow(ent_ldm, cmap="magma")
        ax3.set_xticks([]); ax3.set_yticks([])
        if row_idx == 0:
            ax3.set_title(col_titles[3], fontsize=11, fontweight="bold", pad=10)

        ax4 = fig.add_subplot(gs[row_idx, 4])
        ax4.set_facecolor("#1e1e1e" if is_best else "#2b1a1a")
        ax4.set_xticks([]); ax4.set_yticks([])
        if row_idx == 0:
            ax4.set_title(col_titles[4], fontsize=11, fontweight="bold", pad=10)
        status_txt = "TEXTURE REMODELING" if is_best else "STAGNANT GRANULARITY"
        status_col = "#4ade80" if is_best else "#f87171"
        summary_lines = [
            f"Phenotype: {task.title()}",
            f"Input H:   {h_in:.3f} bits",
            f"CycleGAN ΔH: {dh_cg:+.3f} bits",
            f"CUT GAN  ΔH: {dh_cut:+.3f} bits",
            f"LDM v12  ΔH: {dh_v12:+.3f} bits",
            f"LDM v16  ΔH: {dh_v16:+.3f} (C: {c_in:.1f}->{c_v16:.1f})",
            f"Status: {status_txt}",
        ]
        y_pos = 0.87
        for line in summary_lines:
            c = status_col if "Status" in line else "white"
            fw = "bold" if ("Status" in line or "LDM v16" in line) else "normal"
            ax4.text(0.06, y_pos, line, color=c, fontsize=9.2, fontweight=fw, transform=ax4.transAxes)
            y_pos -= 0.125

    plt.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    out_path = os.path.join(results_dir, out_name)
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()
    if artifact_dir and os.path.exists(artifact_dir):
        shutil.copy2(out_path, os.path.join(artifact_dir, out_name))
    print(f"[OK] Saved Shield 2 Panel -> {out_path}")


def generate_shield3_panel(samples, title, out_name, is_best=True):
    fig = plt.figure(figsize=(20, 16.5), dpi=300)
    gs = gridspec.GridSpec(len(samples), 5, wspace=0.08, hspace=0.20)
    col_titles = [
        "Input Cell Image\n(Source Phenotype)",
        "LDM v16 Stage 2 Output\n(w/ ResNet-18 Decision)",
        "Mask R-CNN Ground Truth\n(Single-Cell Contour)",
        "Hierarchical LayerCAM\n(Layer 3+4 Heatmap)",
        "Cross-Modal Alignment\n(Green: GT, Red: CAM, Yellow: Overlap)",
    ]

    for row_idx, (task, fname) in enumerate(samples):
        in_dir = y_in_dir if task == "aging" else s_in_dir
        ldm_dir = ag_v16_dir if task == "aging" else re_v16_dir
        mask_dict = gt_aging if task == "aging" else gt_reju
        target_class = 0 if task == "aging" else 1

        img_in = cv2.imread(os.path.join(in_dir, fname))[:, :, ::-1]
        img_ldm = cv2.imread(os.path.join(ldm_dir, fname))[:, :, ::-1]
        pil_ldm = Image.open(os.path.join(ldm_dir, fname)).convert("RGB")
        cell_m = mask_dict.get(fname, np.zeros(img_in.shape[:2], dtype=bool))

        tensor_ldm = transform(pil_ldm).unsqueeze(0).to(device)
        cam_resized, probs = layercam.generate_cam(tensor_ldm, target_class=target_class)
        pred_class = int(np.argmax(probs))
        conf = float(probs[pred_class])

        rec = cam_data[(task, fname)]
        mask_iou = float(rec["mask_iou"])
        bbox_iou = float(rec["bbox_iou"])
        energy = float(rec["in_cell_energy_pct"])
        pred_label = rec["predicted_class"]

        overlay = np.zeros((512, 512, 3), dtype=np.float32)
        overlay[:, :, 0] = cam_resized * 255.0
        overlay[:, :, 1] = cell_m.astype(np.float32) * 255.0
        gray_base = cv2.cvtColor(img_ldm, cv2.COLOR_RGB2GRAY)
        gray_3ch = np.stack([gray_base] * 3, axis=-1).astype(np.float32)
        blend = np.clip(0.40 * gray_3ch + 0.60 * overlay, 0, 255).astype(np.uint8)

        ax0 = fig.add_subplot(gs[row_idx, 0])
        ax0.imshow(img_in)
        ax0.set_xticks([]); ax0.set_yticks([])
        if row_idx == 0:
            ax0.set_title(col_titles[0], fontsize=11, fontweight="bold", pad=10)
        ax0.set_ylabel(f"{task.title()}\n{fname[:22]}", fontsize=10, fontweight="bold")

        ax1 = fig.add_subplot(gs[row_idx, 1])
        ax1.imshow(img_ldm)
        ax1.set_xticks([]); ax1.set_yticks([])
        if row_idx == 0:
            ax1.set_title(col_titles[1], fontsize=11, fontweight="bold", pad=10)
        badge_color = "green" if pred_class == target_class else "red"
        ax1.text(0.04, 0.06, f"Pred: {pred_label} ({conf * 100:.1f}%)", transform=ax1.transAxes, color="white",
                 fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor=badge_color, alpha=0.82))

        ax2 = fig.add_subplot(gs[row_idx, 2])
        ax2.imshow(draw_contour(img_ldm, cell_m, color=(0, 255, 0), thickness=2))
        ax2.set_xticks([]); ax2.set_yticks([])
        if row_idx == 0:
            ax2.set_title(col_titles[2], fontsize=11, fontweight="bold", pad=10)
        ax2.text(0.04, 0.06, f"GT Area: {int(np.sum(cell_m)):,} px", transform=ax2.transAxes, color="yellow",
                 fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.72))

        ax3 = fig.add_subplot(gs[row_idx, 3])
        ax3.imshow(cam_resized, cmap="jet")
        ax3.set_xticks([]); ax3.set_yticks([])
        if row_idx == 0:
            ax3.set_title(col_titles[3], fontsize=11, fontweight="bold", pad=10)
        ax3.text(0.04, 0.06, f"In-Cell Energy: {energy:.1f}%", transform=ax3.transAxes, color="white",
                 fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.72))

        ax4 = fig.add_subplot(gs[row_idx, 4])
        ax4.imshow(blend)
        ax4.set_xticks([]); ax4.set_yticks([])
        if row_idx == 0:
            ax4.set_title(col_titles[4], fontsize=11, fontweight="bold", pad=10)
        ax4.text(0.04, 0.06, f"Mask IoU: {mask_iou:.1f}%\nBBox IoU: {bbox_iou:.1f}%", transform=ax4.transAxes, color="white",
                 fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.82))

    plt.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    out_path = os.path.join(results_dir, out_name)
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()
    if artifact_dir and os.path.exists(artifact_dir):
        shutil.copy2(out_path, os.path.join(artifact_dir, out_name))
    print(f"[OK] Saved Shield 3 Panel -> {out_path}")


def main():
    print("=" * 85)
    print("GENERATING 6 PUBLICATION PANELS FOR SHIELDS 1-3 (processed_v5)")
    print("=" * 85, flush=True)

    s1_best, s1_worst = _pick_shield1_samples()
    generate_shield1_panel(s1_best, "Shield 1: Single-Cell Morphometry & Area Dynamics (Exemplar Transitions)", "figure_shield1_morphometry_best.png", is_best=True)
    generate_shield1_panel(s1_worst, "Shield 1: Morphological Failure Modes & Boundary Cases", "figure_shield1_morphometry_worst.png", is_best=False)

    s2_best, s2_worst = _pick_shield2_samples()
    generate_shield2_panel(s2_best, "Shield 2: Cytoplasmic Texture & Shannon Entropy Dynamics (Exemplar Transitions)", "figure_shield2_texture_best.png", is_best=True)
    generate_shield2_panel(s2_worst, "Shield 2: Intracellular Texture Failure Modes & Weak Granularity Shift", "figure_shield2_texture_worst.png", is_best=False)

    s3_best, s3_worst = _pick_shield3_samples()
    generate_shield3_panel(s3_best, "Shield 3: Explainable AI & Hierarchical LayerCAM Alignment (Exemplar Cases)", "figure_shield3_layercam_best.png", is_best=True)
    generate_shield3_panel(s3_worst, "Shield 3: Spatial Misalignment & Low-Saliency Edge Cases", "figure_shield3_layercam_worst.png", is_best=False)

    layercam.remove_hooks()
    print("\n[FINISHED] All 6 publication panels generated cleanly!")


if __name__ == "__main__":
    main()
