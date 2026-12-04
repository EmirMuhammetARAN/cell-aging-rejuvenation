"""5-Seed Sensitivity, Dual-Judge, and Determinism Benchmark for CUT GAN, CycleGAN v2, and LDM."""

import argparse
import gc
import json
import os
import random
import sys

import numpy as np
import skimage.metrics
import torch

# Fairness: all four models are evaluated in full FP32 (LDMs already run fp32 inference).
GAN_INFERENCE_AMP = False
from PIL import Image
from pytorch_fid import fid_score
from torchvision import transforms
from torchvision.transforms import functional as TF
from tqdm import tqdm

current_file = os.path.abspath(__file__)
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.benchmark_config import OUTPUT_JPEG_QUALITY  # noqa: E402  (12.26: q95 = the real crops' format)
from src.utils.image_io import save_jpeg, stale  # noqa: E402
from models.classifier.classifier import Classifier
from models.classifier.passage_clock import get_default_v3_5_ckpt, load_passage_clock, predict_passages
from models.cut.generator import CUTGenerator
from models.cyclegan.cyclegan_gan_model import CycleGANModel
from models.cyclegan.discriminator import Discriminator
from models.cyclegan.generator_resnet import GeneratorResNet

IMG_EXTS = (".jpg", ".jpeg", ".png")
SEEDS = [42, 1024, 2026, 7777, 9999]

TEST_YOUNG = os.path.join(root_dir, "data", "processed_v5", "test", "young")
TEST_SENES = os.path.join(root_dir, "data", "processed_v5", "test", "senescent")
CLASSIFIER_CKPT = os.path.join(root_dir, "checkpoints", "classifier", "classifier_v2_5_resnet.pth")

CUT_OUTPUT_BASE = os.path.join(root_dir, "results", "generated", "cut_seed_sweep")
CYCLEGAN_OUTPUT_BASE = os.path.join(root_dir, "results", "generated", "cyclegan_seed_sweep")
LDM_SEED_BASE = os.path.join(root_dir, "results", "generated", "seed_sweep")

RESULTS_JSON = os.path.join(root_dir, "results", "generated", "gan_seed_sweep_results.json")
THREE_WAY_JSON = os.path.join(root_dir, "results", "generated", "three_way_seed_invariance_comparison.json")


def list_images(folder: str):
    return sorted([f for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS)])


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def resolve_epoch(epoch_arg: str, sweep_json_path: str, ckpt_dir: str, prefix: str):
    if epoch_arg != "auto":
        ep = int(epoch_arg)
        ckpt_path = os.path.join(ckpt_dir, f"{prefix}{ep}.pth")
        return ep, (ckpt_path if os.path.exists(ckpt_path) else None), "cli"

    if os.path.exists(sweep_json_path):
        try:
            with open(sweep_json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and data.get("best_epoch") is not None:
                ep = int(data["best_epoch"])
                ckpt_path = os.path.join(ckpt_dir, f"{prefix}{ep}.pth")
                if os.path.exists(ckpt_path):
                    return ep, ckpt_path, f"sweep_json:{os.path.basename(sweep_json_path)}"
        except Exception:
            pass

    if os.path.isdir(ckpt_dir):
        candidates = []
        for fn in os.listdir(ckpt_dir):
            if fn.startswith(prefix) and fn.endswith(".pth"):
                stem = fn[len(prefix):-4]
                if stem.isdigit():
                    candidates.append(int(stem))
        if candidates:
            ep = max(candidates)
            return ep, os.path.join(ckpt_dir, f"{prefix}{ep}.pth"), "highest_ckpt"

    return None, None, "missing"


def evaluate_folder_resnet(folder_path: str, file_list: list, classifier: Classifier, cls_transform, target_label: int, device: str):
    correct = 0
    confs = []
    preds = {}
    with torch.no_grad():
        for fname in file_list:
            img_p = os.path.join(folder_path, fname)
            img = cls_transform(Image.open(img_p).convert("RGB")).unsqueeze(0).to(device)
            probs = torch.softmax(classifier(img), dim=1)
            pred = probs.argmax(dim=1).item()
            conf = probs[0, target_label].item() * 100.0
            confs.append(conf)
            preds[fname] = {"pred": pred, "conf": conf}
            if pred == target_label:
                correct += 1
    acc = (correct / len(file_list)) * 100.0 if file_list else 0.0
    mean_conf = float(np.mean(confs)) if confs else 0.0
    std_conf = float(np.std(confs)) if confs else 0.0
    return acc, mean_conf, std_conf, preds


def evaluate_folder_passage(folder_path: str, file_list: list, clock_model, clock_meta: dict, device: str):
    if not file_list:
        return 0.0
    imgs = torch.stack([TF.to_tensor(Image.open(os.path.join(folder_path, fn)).convert("RGB")) for fn in file_list])
    preds = predict_passages(clock_model, imgs, device=device, bs=48, meta=clock_meta)
    return float(np.mean(preds))


def eval_dual_fid(folder_path: str, file_list: list, inc_model, mu_y, sig_y, mu_s, sig_s, device: str):
    paths = [os.path.join(folder_path, f) for f in file_list]
    mu, sig = fid_score.calculate_activation_statistics(
        paths, inc_model, batch_size=32, dims=2048, device=device, num_workers=0
    )
    fid_y = float(fid_score.calculate_frechet_distance(mu, sig, mu_y, sig_y))
    fid_s = float(fid_score.calculate_frechet_distance(mu, sig, mu_s, sig_s))
    return fid_y, fid_s


def evaluate_seed_outputs(
    seed: int,
    aging_dir: str,
    reju_dir: str,
    young_files: list,
    senes_files: list,
    classifier: Classifier,
    cls_transform,
    clock_model,
    clock_meta: dict,
    real_young_mean_p: float,
    real_senes_mean_p: float,
    inc_model,
    mu_y,
    sig_y,
    mu_s,
    sig_s,
    device: str,
    tag: str,
):
    acc_a, conf_a, _, preds_a = evaluate_folder_resnet(aging_dir, young_files, classifier, cls_transform, 0, device)
    acc_r, conf_r, _, preds_r = evaluate_folder_resnet(reju_dir, senes_files, classifier, cls_transform, 1, device)
    total_n = len(young_files) + len(senes_files)
    overall_acc = ((acc_a * len(young_files)) + (acc_r * len(senes_files))) / total_n
    overall_conf = ((conf_a * len(young_files)) + (conf_r * len(senes_files))) / total_n

    aging_mean_p = evaluate_folder_passage(aging_dir, young_files, clock_model, clock_meta, device)
    reju_mean_p = evaluate_folder_passage(reju_dir, senes_files, clock_model, clock_meta, device)
    aging_delta_p = float(aging_mean_p - real_young_mean_p)
    reju_delta_p = float(reju_mean_p - real_senes_mean_p)

    aging_fid_y, aging_fid_s = eval_dual_fid(aging_dir, young_files, inc_model, mu_y, sig_y, mu_s, sig_s, device)
    reju_fid_y, reju_fid_s = eval_dual_fid(reju_dir, senes_files, inc_model, mu_y, sig_y, mu_s, sig_s, device)

    print(
        f"     [{tag}] Seed {seed} -> Aging ACC={acc_a:.2f}% FID_S={aging_fid_s:.2f} dP={aging_delta_p:+.2f} | "
        f"Reju ACC={acc_r:.2f}% FID_Y={reju_fid_y:.2f} dP={reju_delta_p:+.2f} | Overall ACC={overall_acc:.2f}%"
    )

    rec = {
        "seed": seed,
        "aging_acc": float(acc_a),
        "aging_conf": float(conf_a),
        "aging_fid": aging_fid_s,
        "aging_fid_vs_senes": aging_fid_s,
        "aging_fid_vs_young": aging_fid_y,
        "aging_mean_passage": aging_mean_p,
        "aging_delta_p": aging_delta_p,
        "reju_acc": float(acc_r),
        "reju_conf": float(conf_r),
        "reju_fid": reju_fid_y,
        "reju_fid_vs_young": reju_fid_y,
        "reju_fid_vs_senes": reju_fid_s,
        "reju_mean_passage": reju_mean_p,
        "reju_delta_p": reju_delta_p,
        "overall_acc": float(overall_acc),
        "overall_conf": float(overall_conf),
    }
    return rec, preds_a, preds_r


def run_cut_seed_sweep(
    cut_ckpt: str,
    cut_epoch: int,
    force_regen: bool,
    classifier,
    cls_transform,
    transform_gen,
    clock_model,
    clock_meta,
    real_young_mean_p,
    real_senes_mean_p,
    inc_model,
    mu_y,
    sig_y,
    mu_s,
    sig_s,
    young_files,
    senes_files,
    device: str,
):
    print("\n" + "=" * 80)
    print(f"STARTING CUT GAN (EPOCH {cut_epoch}) 5-SEED EVALUATION")
    print("=" * 80)
    os.makedirs(CUT_OUTPUT_BASE, exist_ok=True)

    aging_G = CUTGenerator(num_residual_blocks=9)
    reju_G = CUTGenerator(num_residual_blocks=9)
    ckpt = torch.load(cut_ckpt, map_location=device)
    aging_G.load_state_dict(ckpt["aging_G"])
    reju_G.load_state_dict(ckpt["reju_G"])
    aging_G.to(device, memory_format=torch.channels_last).eval()
    reju_G.to(device, memory_format=torch.channels_last).eval()

    seed_results = []
    all_seed_preds_aging = {}
    all_seed_preds_reju = {}

    for seed in SEEDS:
        set_seed(seed)
        seed_dir = os.path.join(CUT_OUTPUT_BASE, f"seed_{seed}")
        aging_dir = os.path.join(seed_dir, "aging")
        reju_dir = os.path.join(seed_dir, "rejuv")
        os.makedirs(aging_dir, exist_ok=True)
        os.makedirs(reju_dir, exist_ok=True)

        for fname in tqdm(young_files, desc=f"CUT Ep{cut_epoch} Aging (Seed {seed})", leave=False):
            out_p = os.path.join(aging_dir, fname)
            if force_regen or stale(out_p, OUTPUT_JPEG_QUALITY):
                img = transform_gen(Image.open(os.path.join(TEST_YOUNG, fname)).convert("RGB")).unsqueeze(0).to(
                    device, memory_format=torch.channels_last
                )
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=GAN_INFERENCE_AMP):
                        fake = aging_G(img)
                fake = (fake.squeeze(0).cpu().float() * 0.5 + 0.5).clamp(0, 1)
                save_jpeg(fake, out_p, OUTPUT_JPEG_QUALITY)

        for fname in tqdm(senes_files, desc=f"CUT Ep{cut_epoch} Reju (Seed {seed})", leave=False):
            out_p = os.path.join(reju_dir, fname)
            if force_regen or stale(out_p, OUTPUT_JPEG_QUALITY):
                img = transform_gen(Image.open(os.path.join(TEST_SENES, fname)).convert("RGB")).unsqueeze(0).to(
                    device, memory_format=torch.channels_last
                )
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=GAN_INFERENCE_AMP):
                        fake = reju_G(img)
                fake = (fake.squeeze(0).cpu().float() * 0.5 + 0.5).clamp(0, 1)
                save_jpeg(fake, out_p, OUTPUT_JPEG_QUALITY)

        rec, preds_a, preds_r = evaluate_seed_outputs(
            seed, aging_dir, reju_dir, young_files, senes_files,
            classifier, cls_transform, clock_model, clock_meta,
            real_young_mean_p, real_senes_mean_p,
            inc_model, mu_y, sig_y, mu_s, sig_s, device, f"CUT Ep{cut_epoch}"
        )
        all_seed_preds_aging[seed] = preds_a
        all_seed_preds_reju[seed] = preds_r
        seed_results.append(rec)

    del aging_G, reju_G, ckpt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return seed_results, all_seed_preds_aging, all_seed_preds_reju


def run_cyclegan_seed_sweep(
    cyclegan_ckpt: str,
    cyclegan_epoch: int,
    force_regen: bool,
    classifier,
    cls_transform,
    transform_gen,
    clock_model,
    clock_meta,
    real_young_mean_p,
    real_senes_mean_p,
    inc_model,
    mu_y,
    sig_y,
    mu_s,
    sig_s,
    young_files,
    senes_files,
    device: str,
):
    print("\n" + "=" * 80)
    print(f"STARTING CYCLEGAN v2 (EPOCH {cyclegan_epoch}) 5-SEED EVALUATION")
    print("=" * 80)
    os.makedirs(CYCLEGAN_OUTPUT_BASE, exist_ok=True)

    model = CycleGANModel(GeneratorResNet, Discriminator, device, use_lpips=False)
    checkpoint = torch.load(cyclegan_ckpt, map_location=device)
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
    else:
        model.load_state_dict(checkpoint)
    model.to(device, memory_format=torch.channels_last).eval()

    seed_results = []
    all_seed_preds_aging = {}
    all_seed_preds_reju = {}

    for seed in SEEDS:
        set_seed(seed)
        seed_dir = os.path.join(CYCLEGAN_OUTPUT_BASE, f"seed_{seed}")
        aging_dir = os.path.join(seed_dir, "aging")
        reju_dir = os.path.join(seed_dir, "rejuv")
        os.makedirs(aging_dir, exist_ok=True)
        os.makedirs(reju_dir, exist_ok=True)

        for fname in tqdm(young_files, desc=f"CycleGAN Ep{cyclegan_epoch} Aging (Seed {seed})", leave=False):
            out_p = os.path.join(aging_dir, fname)
            if force_regen or stale(out_p, OUTPUT_JPEG_QUALITY):
                img = transform_gen(Image.open(os.path.join(TEST_YOUNG, fname)).convert("RGB")).unsqueeze(0).to(
                    device, memory_format=torch.channels_last
                )
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=GAN_INFERENCE_AMP):
                        fake = model.G_AB(img)
                fake = (fake.squeeze(0).cpu().float() * 0.5 + 0.5).clamp(0, 1)
                save_jpeg(fake, out_p, OUTPUT_JPEG_QUALITY)

        for fname in tqdm(senes_files, desc=f"CycleGAN Ep{cyclegan_epoch} Reju (Seed {seed})", leave=False):
            out_p = os.path.join(reju_dir, fname)
            if force_regen or stale(out_p, OUTPUT_JPEG_QUALITY):
                img = transform_gen(Image.open(os.path.join(TEST_SENES, fname)).convert("RGB")).unsqueeze(0).to(
                    device, memory_format=torch.channels_last
                )
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=GAN_INFERENCE_AMP):
                        fake = model.G_BA(img)
                fake = (fake.squeeze(0).cpu().float() * 0.5 + 0.5).clamp(0, 1)
                save_jpeg(fake, out_p, OUTPUT_JPEG_QUALITY)

        rec, preds_a, preds_r = evaluate_seed_outputs(
            seed, aging_dir, reju_dir, young_files, senes_files,
            classifier, cls_transform, clock_model, clock_meta,
            real_young_mean_p, real_senes_mean_p,
            inc_model, mu_y, sig_y, mu_s, sig_s, device, f"CycleGAN Ep{cyclegan_epoch}"
        )
        all_seed_preds_aging[seed] = preds_a
        all_seed_preds_reju[seed] = preds_r
        seed_results.append(rec)

    del model, checkpoint
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return seed_results, all_seed_preds_aging, all_seed_preds_reju


def evaluate_ldm_seed_sweep(
    classifier,
    cls_transform,
    clock_model,
    clock_meta,
    real_young_mean_p,
    real_senes_mean_p,
    inc_model,
    mu_y,
    sig_y,
    mu_s,
    sig_s,
    young_files,
    senes_files,
    device: str,
):
    print("\n" + "=" * 80)
    print("EVALUATING PRECOMPUTED LDM v12 5-SEED RESULTS")
    print("=" * 80)

    seed_results = []
    all_seed_preds_aging = {}
    all_seed_preds_reju = {}

    for seed in SEEDS:
        seed_dir = os.path.join(LDM_SEED_BASE, f"seed_{seed}")
        aging_dir = os.path.join(seed_dir, "aging")
        reju_dir = os.path.join(seed_dir, "rejuv")
        if not os.path.exists(aging_dir) or not os.path.exists(reju_dir):
            print(f"[!] Warning: LDM seed {seed} directory missing at {seed_dir}, skipping.")
            continue

        rec, preds_a, preds_r = evaluate_seed_outputs(
            seed, aging_dir, reju_dir, young_files, senes_files,
            classifier, cls_transform, clock_model, clock_meta,
            real_young_mean_p, real_senes_mean_p,
            inc_model, mu_y, sig_y, mu_s, sig_s, device, "LDM v12"
        )
        all_seed_preds_aging[seed] = preds_a
        all_seed_preds_reju[seed] = preds_r
        seed_results.append(rec)

    return seed_results, all_seed_preds_aging, all_seed_preds_reju


def compute_cross_seed_determinism(base_dir: str, file_list: list, subfolder: str):
    """Verifies whether generated images across seeds are pixel-identical or stochastic."""
    max_l1 = 0.0
    max_linf = 0.0
    ssim_list = []
    dir_42 = os.path.join(base_dir, "seed_42", subfolder)
    dir_9999 = os.path.join(base_dir, "seed_9999", subfolder)

    for fname in file_list:
        p1 = os.path.join(dir_42, fname)
        p2 = os.path.join(dir_9999, fname)
        if os.path.exists(p1) and os.path.exists(p2):
            im1 = np.array(Image.open(p1).convert("RGB")).astype(np.float32)
            im2 = np.array(Image.open(p2).convert("RGB")).astype(np.float32)
            diff = np.abs(im1 - im2)
            max_l1 = max(max_l1, float(np.mean(diff)))
            max_linf = max(max_linf, float(np.max(diff)))
            ssim_list.append(skimage.metrics.structural_similarity(im1, im2, channel_axis=2, data_range=255))

    mean_ssim = float(np.mean(ssim_list)) if ssim_list else 1.0
    return max_l1, max_linf, mean_ssim


def compute_consensus(all_seed_preds: dict, file_list: list, target_label: int):
    active_seeds = [s for s in SEEDS if s in all_seed_preds]
    if not active_seeds or not file_list:
        return 0.0, 0.0
    unanimous = 0
    supermaj = 0
    n_seeds = len(active_seeds)
    sup_thresh = max(1, n_seeds - 1)
    for fname in file_list:
        correct_count = sum(1 for s in active_seeds if all_seed_preds[s][fname]["pred"] == target_label)
        if correct_count == n_seeds:
            unanimous += 1
        if correct_count >= sup_thresh:
            supermaj += 1
    total = len(file_list)
    return (unanimous / total) * 100.0, (supermaj / total) * 100.0


def aggregate_stats(results: list):
    keys = [
        "aging_acc", "aging_fid", "aging_fid_vs_young", "aging_delta_p",
        "reju_acc", "reju_fid", "reju_fid_vs_senes", "reju_delta_p",
        "overall_acc",
    ]
    out = {}
    for k in keys:
        vals = [r[k] for r in results]
        out[f"{k}_mean"] = float(np.mean(vals)) if vals else 0.0
        out[f"{k}_std"] = float(np.std(vals)) if vals else 0.0
    return out


def build_model_entry(per_seed, preds_a, preds_r, base_dir, young_files, senes_files, epoch=None):
    stats = aggregate_stats(per_seed)
    l1_a, linf_a, ssim_a = compute_cross_seed_determinism(base_dir, young_files, "aging")
    l1_r, linf_r, ssim_r = compute_cross_seed_determinism(base_dir, senes_files, "rejuv")
    unan_a, sup_a = compute_consensus(preds_a, young_files, 0)
    unan_r, sup_r = compute_consensus(preds_r, senes_files, 1)
    entry = {
        "per_seed": per_seed,
        "summary": stats,
        "determinism": {
            "aging_l1_diff": l1_a,
            "aging_linf_diff": linf_a,
            "aging_pairwise_ssim": ssim_a,
            "reju_l1_diff": l1_r,
            "reju_linf_diff": linf_r,
            "reju_pairwise_ssim": ssim_r,
            "aging_unanimous_5_of_5": unan_a,
            "aging_supermajority_4_of_5": sup_a,
            "reju_unanimous_5_of_5": unan_r,
            "reju_supermajority_4_of_5": sup_r,
        },
    }
    if epoch is not None:
        entry["epoch"] = epoch
    return entry


def parse_args():
    p = argparse.ArgumentParser(description="5-seed test evaluation for CycleGAN v2, CUT GAN, and precomputed LDM v12")
    p.add_argument(
        "--models",
        choices=["auto", "cyclegan", "cut", "ldm", "all"],
        default="auto",
        help="Which model(s) to evaluate (default: auto skips untrained models)",
    )
    p.add_argument(
        "--cyclegan_epoch",
        default="auto",
        help="CycleGAN v2 epoch or 'auto' (reads val sweep best_epoch, fallback highest ckpt)",
    )
    p.add_argument(
        "--cut_epoch",
        default="auto",
        help="CUT GAN epoch or 'auto' (reads cut sweep best_epoch, fallback highest ckpt)",
    )
    p.add_argument("--force_regen", action="store_true", help="Regenerate cached seed images")
    return p.parse_args()


def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = False  # deterministic algorithm choice, matches LDM inference
    torch.backends.cuda.matmul.allow_tf32 = False  # strict FP32, matches LDM inference
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cg_epoch, cg_ckpt, cg_src = resolve_epoch(
        args.cyclegan_epoch,
        os.path.join(root_dir, "results", "generated", "cyclegan_v2_sweep", "cyclegan_v2_val_sweep_metrics.json"),
        os.path.join(root_dir, "checkpoints", "cyclegan"),
        "cyclegan_v2_epoch_",
    )
    cut_epoch, cut_ckpt, cut_src = resolve_epoch(
        args.cut_epoch,
        os.path.join(root_dir, "results", "generated", "cut_sweep", "cut_sweep_metrics.json"),
        os.path.join(root_dir, "checkpoints", "cut"),
        "cut_epoch_",
    )
    has_ldm_precomputed = all(
        os.path.exists(os.path.join(LDM_SEED_BASE, f"seed_{s}", "aging"))
        and os.path.exists(os.path.join(LDM_SEED_BASE, f"seed_{s}", "rejuv"))
        for s in SEEDS
    )

    if args.models == "auto":
        run_cut = cut_ckpt is not None
        run_cg = cg_ckpt is not None
        run_ldm = has_ldm_precomputed
    elif args.models == "all":
        run_cut = cut_ckpt is not None
        run_cg = cg_ckpt is not None
        run_ldm = has_ldm_precomputed
    else:
        run_cut = args.models == "cut"
        run_cg = args.models == "cyclegan"
        run_ldm = args.models == "ldm"

    if run_cg and cg_ckpt is None:
        raise FileNotFoundError("CycleGAN checkpoint not found for requested --cyclegan_epoch")
    if run_cut and cut_ckpt is None:
        raise FileNotFoundError("CUT checkpoint not found for requested --cut_epoch")
    if run_ldm and not has_ldm_precomputed:
        raise FileNotFoundError(f"Precomputed LDM 5-seed folders not found under {LDM_SEED_BASE}")

    if not (run_cut or run_cg or run_ldm):
        raise RuntimeError("No trained models or precomputed seed outputs found to evaluate.")

    print("=" * 80)
    print("   5-SEED BENCHMARK SUITE (DUAL-JUDGE + DUAL-FID)")
    print("=" * 80)
    print(f"Seeds: {SEEDS} | Device: {device}")
    print(f"Resolved CycleGAN v2: ep={cg_epoch} ({cg_src}) | run={run_cg}")
    print(f"Resolved CUT GAN:     ep={cut_epoch} ({cut_src}) | run={run_cut}")
    print(f"Precomputed LDM v12:  ready={has_ldm_precomputed} | run={run_ldm}")

    transform_gen = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    cls_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    classifier = Classifier(output_size=2).to(device)
    classifier.load_state_dict(torch.load(CLASSIFIER_CKPT, map_location=device))
    classifier.eval()

    clock_model, clock_meta = load_passage_clock(get_default_v3_5_ckpt(root_dir), device=device)

    young_files = list_images(TEST_YOUNG)
    senes_files = list_images(TEST_SENES)
    print(f"Cohort (test): Aging={len(young_files)} cells, Rejuvenation={len(senes_files)} cells")

    real_young_mean_p = evaluate_folder_passage(TEST_YOUNG, young_files, clock_model, clock_meta, device)
    real_senes_mean_p = evaluate_folder_passage(TEST_SENES, senes_files, clock_model, clock_meta, device)
    print(f"Real test baseline PassageClock v3.5: Young={real_young_mean_p:.2f}P | Senescent={real_senes_mean_p:.2f}P")

    block_idx = fid_score.InceptionV3.BLOCK_INDEX_BY_DIM[2048]
    inc_model = fid_score.InceptionV3([block_idx]).to(device).eval()
    young_paths = [os.path.join(TEST_YOUNG, f) for f in young_files]
    senes_paths = [os.path.join(TEST_SENES, f) for f in senes_files]
    mu_y, sig_y = fid_score.calculate_activation_statistics(
        young_paths, inc_model, batch_size=32, dims=2048, device=device, num_workers=0
    )
    mu_s, sig_s = fid_score.calculate_activation_statistics(
        senes_paths, inc_model, batch_size=32, dims=2048, device=device, num_workers=0
    )

    full_output = {
        "seeds": SEEDS,
        "cyclegan_epoch": cg_epoch if run_cg else None,
        "cut_epoch": cut_epoch if run_cut else None,
        "cohort": {"aging_young_cells": len(young_files), "rejuv_senescent_cells": len(senes_files)},
        "real_input_passages": {
            "young_mean_p": real_young_mean_p,
            "senescent_mean_p": real_senes_mean_p,
        },
        "models_evaluated": [],
    }
    table_rows = []

    if run_cut:
        cut_res, cut_pa, cut_pr = run_cut_seed_sweep(
            cut_ckpt, cut_epoch, args.force_regen, classifier, cls_transform, transform_gen,
            clock_model, clock_meta, real_young_mean_p, real_senes_mean_p,
            inc_model, mu_y, sig_y, mu_s, sig_s, young_files, senes_files, device
        )
        entry = build_model_entry(cut_res, cut_pa, cut_pr, CUT_OUTPUT_BASE, young_files, senes_files, epoch=cut_epoch)
        full_output["cut_gan"] = entry
        full_output[f"cut_gan_epoch_{cut_epoch}"] = entry
        full_output["models_evaluated"].append("cut_gan")
        table_rows.append((f"CUT GAN (Ep {cut_epoch})", entry, "det."))

    if run_cg:
        cg_res, cg_pa, cg_pr = run_cyclegan_seed_sweep(
            cg_ckpt, cg_epoch, args.force_regen, classifier, cls_transform, transform_gen,
            clock_model, clock_meta, real_young_mean_p, real_senes_mean_p,
            inc_model, mu_y, sig_y, mu_s, sig_s, young_files, senes_files, device
        )
        entry = build_model_entry(cg_res, cg_pa, cg_pr, CYCLEGAN_OUTPUT_BASE, young_files, senes_files, epoch=cg_epoch)
        full_output["cyclegan_v2"] = entry
        full_output[f"cyclegan_epoch_{cg_epoch}"] = entry
        full_output["models_evaluated"].append("cyclegan_v2")
        table_rows.append((f"CycleGAN v2 (Ep {cg_epoch})", entry, "det."))

    if run_ldm:
        ldm_res, ldm_pa, ldm_pr = evaluate_ldm_seed_sweep(
            classifier, cls_transform, clock_model, clock_meta, real_young_mean_p, real_senes_mean_p,
            inc_model, mu_y, sig_y, mu_s, sig_s, young_files, senes_files, device
        )
        if ldm_res:
            entry = build_model_entry(ldm_res, ldm_pa, ldm_pr, LDM_SEED_BASE, young_files, senes_files, epoch=300)
            full_output["ldm_v12_epoch_300"] = entry
            full_output["models_evaluated"].append("ldm_v12_epoch_300")
            table_rows.append(("LDM v12 (Ep 300)", entry, "stoch."))

    os.makedirs(os.path.dirname(RESULTS_JSON), exist_ok=True)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(full_output, f, indent=2)
    with open(THREE_WAY_JSON, "w", encoding="utf-8") as f:
        json.dump(full_output, f, indent=2)

    print("\n" + "=" * 105)
    print("                      5-SEED COMPARISON SUMMARY")
    print("=" * 105)
    print(f"{'Model':<24} | {'Overall ACC':<16} | {'Aging FID':<15} | {'Rejuv FID':<15} | {'Age dP':<8} | {'Rej dP':<8} | {'SSIM'}")
    print("-" * 105)
    for label, entry, det_lbl in table_rows:
        s = entry["summary"]
        ssim_a = entry["determinism"]["aging_pairwise_ssim"]
        print(
            f"{label:<24} | {s['overall_acc_mean']:5.2f} +/- {s['overall_acc_std']:4.2f}% | "
            f"{s['aging_fid_mean']:5.2f} +/- {s['aging_fid_std']:4.2f} | "
            f"{s['reju_fid_mean']:5.2f} +/- {s['reju_fid_std']:4.2f} | "
            f"{s['aging_delta_p_mean']:+7.2f} | {s['reju_delta_p_mean']:+7.2f} | {ssim_a:.4f} ({det_lbl})"
        )
    print("=" * 105)
    print(f"\n[OK] Results saved to {RESULTS_JSON}")


if __name__ == "__main__":
    main()
