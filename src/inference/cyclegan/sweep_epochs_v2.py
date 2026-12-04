"""CycleGAN v2: Sweep epoch checkpoints on processed_v5 and evaluate with ResNet-18 v2.5, PassageClock v3.5, and FID."""

import argparse
import gc
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

# Fairness: all four models are evaluated in full FP32 (LDMs already run fp32 inference).
GAN_INFERENCE_AMP = False
from PIL import Image
from pytorch_fid import fid_score
from torchvision import transforms
from torchvision.transforms import functional as TF
from tqdm import tqdm

current_file = os.path.abspath(__file__)
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file))))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.benchmark_config import OUTPUT_JPEG_QUALITY  # noqa: E402  (12.26: q95 = the real crops' format)
from src.utils.image_io import save_jpeg, stale  # noqa: E402
from models.classifier.classifier import Classifier
from models.classifier.passage_clock import get_default_v3_5_ckpt, load_passage_clock, predict_passages
from models.cyclegan.cyclegan_gan_model import CycleGANModel
from models.cyclegan.discriminator import Discriminator
from models.cyclegan.generator_resnet import GeneratorResNet

IMG_EXTS = (".jpg", ".jpeg", ".png")


def list_images(folder: str):
    return sorted([f for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS)])


def eval_resnet_folder(folder: str, files: list, classifier: Classifier, cls_transform, target_label: int, device: str):
    correct = 0
    confs = []
    with torch.no_grad():
        for img_name in files:
            img = cls_transform(Image.open(os.path.join(folder, img_name)).convert("RGB")).unsqueeze(0).to(device)
            probs = torch.softmax(classifier(img), dim=1)
            pred = probs.argmax(dim=1).item()
            confs.append(probs[0, target_label].item() * 100.0)
            if pred == target_label:
                correct += 1
    total = len(files)
    acc = (correct / total) * 100.0 if total else 0.0
    mean_conf = float(np.mean(confs)) if confs else 0.0
    return acc, mean_conf


def eval_passage_folder(folder: str, files: list, clock_model, clock_meta: dict, device: str):
    if not files:
        return 0.0
    imgs = torch.stack([TF.to_tensor(Image.open(os.path.join(folder, fn)).convert("RGB")) for fn in files])
    preds = predict_passages(clock_model, imgs, device=device, bs=48, meta=clock_meta)
    return float(np.mean(preds))


def select_best_epoch(results: list):
    qualified = [r for r in results if r["overall_acc"] >= 75.0 and min(r["aging_acc"], r["reju_acc"]) >= 60.0]
    if qualified:
        best_rec = min(qualified, key=lambda r: r["mean_fid"])
        rule = "min(mean_fid) among epochs with overall_acc >= 75.0 and min(aging_acc, reju_acc) >= 60.0"
    else:
        best_rec = max(results, key=lambda r: r["overall_acc"] - 0.25 * r["mean_fid"])
        rule = "fallback max(overall_acc - 0.25 * mean_fid)"
    return best_rec, rule


def parse_args():
    p = argparse.ArgumentParser(description="CycleGAN v2 epoch sweep evaluation on processed_v5")
    p.add_argument("--split", choices=["val", "test"], default="val", help="Split to evaluate (default: val)")
    p.add_argument(
        "--output_dir",
        default=os.path.join(root_dir, "results", "generated", "cyclegan_v2_sweep"),
        help="Output directory for generated images and sweep metrics",
    )
    p.add_argument("--epochs", type=int, nargs="+", default=None, help="Optional subset of epochs to evaluate")
    p.add_argument("--force", action="store_true", help="Regenerate existing images instead of resuming")
    return p.parse_args()


def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = False  # deterministic algorithm choice, matches LDM inference
    device = "cuda" if torch.cuda.is_available() else "cpu"

    eval_young_dir = os.path.join(root_dir, "data", "processed_v5", args.split, "young")
    eval_senes_dir = os.path.join(root_dir, "data", "processed_v5", args.split, "senescent")
    ckpt_dir = os.path.join(root_dir, "checkpoints", "cyclegan")
    output_base = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(root_dir, args.output_dir)
    os.makedirs(output_base, exist_ok=True)

    discovered = sorted(
        int(f.replace("cyclegan_v2_epoch_", "").replace(".pth", ""))
        for f in os.listdir(ckpt_dir)
        if f.startswith("cyclegan_v2_epoch_") and f.endswith(".pth")
    )
    if args.epochs is not None:
        epoch_set = set(args.epochs)
        epochs = [e for e in discovered if e in epoch_set]
    else:
        epochs = discovered

    if not epochs:
        raise FileNotFoundError(f"No matching cyclegan_v2_epoch_*.pth checkpoints found in {ckpt_dir}")

    print(f"Split: {args.split} | Output: {output_base}")
    print(f"Found checkpoints for epochs: {epochs}")
    print("=" * 80)

    transform_gen = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    cls_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    young_files = list_images(eval_young_dir)
    senes_files = list_images(eval_senes_dir)
    young_paths = [os.path.join(eval_young_dir, f) for f in young_files]
    senes_paths = [os.path.join(eval_senes_dir, f) for f in senes_files]
    print(f"Cohort ({args.split}): Young={len(young_files)}, Senescent={len(senes_files)}")

    classifier = Classifier(output_size=2)
    classifier.load_state_dict(
        torch.load(os.path.join(root_dir, "checkpoints", "classifier", "classifier_v2_5_resnet.pth"), map_location=device)
    )
    classifier.to(device).eval()

    clock_model, clock_meta = load_passage_clock(get_default_v3_5_ckpt(root_dir), device=device)

    real_young_mean_p = eval_passage_folder(eval_young_dir, young_files, clock_model, clock_meta, device)
    real_senes_mean_p = eval_passage_folder(eval_senes_dir, senes_files, clock_model, clock_meta, device)
    print(f"Real input mean passages ({args.split}): Young={real_young_mean_p:.2f}P | Senescent={real_senes_mean_p:.2f}P")

    block_idx = fid_score.InceptionV3.BLOCK_INDEX_BY_DIM[2048]
    inc_model = fid_score.InceptionV3([block_idx]).to(device).eval()
    mu_young, sig_young = fid_score.calculate_activation_statistics(
        young_paths, inc_model, batch_size=32, dims=2048, device=device, num_workers=0
    )
    mu_senes, sig_senes = fid_score.calculate_activation_statistics(
        senes_paths, inc_model, batch_size=32, dims=2048, device=device, num_workers=0
    )

    results = []
    for epoch in epochs:
        ckpt_path = os.path.join(ckpt_dir, f"cyclegan_v2_epoch_{epoch}.pth")
        out_dir = os.path.join(output_base, f"epoch_{epoch}")
        aging_dir = os.path.join(out_dir, "aging")
        reju_dir = os.path.join(out_dir, "rejuvenation")
        os.makedirs(aging_dir, exist_ok=True)
        os.makedirs(reju_dir, exist_ok=True)

        pending_a = [f for f in young_files if args.force or stale(os.path.join(aging_dir, f), OUTPUT_JPEG_QUALITY)]
        pending_r = [f for f in senes_files if args.force or stale(os.path.join(reju_dir, f), OUTPUT_JPEG_QUALITY)]

        if pending_a or pending_r:
            model = CycleGANModel(GeneratorResNet, Discriminator, device, use_lpips=False)
            checkpoint = torch.load(ckpt_path, map_location=device)
            if isinstance(checkpoint, dict) and "model_state" in checkpoint:
                model.load_state_dict(checkpoint["model_state"])
            else:
                model.load_state_dict(checkpoint)
            model.to(device, memory_format=torch.channels_last)
            model.eval()

            for img_name in tqdm(pending_a, desc=f"Ep{epoch} aging", leave=False):
                img = transform_gen(Image.open(os.path.join(eval_young_dir, img_name)).convert("RGB"))
                img = img.unsqueeze(0).to(device, memory_format=torch.channels_last)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=GAN_INFERENCE_AMP):
                        fake = model.G_AB(img)
                fake = (fake.squeeze(0).cpu().float() * 0.5 + 0.5).clamp(0, 1)
                save_jpeg(fake, os.path.join(aging_dir, img_name), OUTPUT_JPEG_QUALITY)

            for img_name in tqdm(pending_r, desc=f"Ep{epoch} reju", leave=False):
                img = transform_gen(Image.open(os.path.join(eval_senes_dir, img_name)).convert("RGB"))
                img = img.unsqueeze(0).to(device, memory_format=torch.channels_last)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=GAN_INFERENCE_AMP):
                        fake = model.G_BA(img)
                fake = (fake.squeeze(0).cpu().float() * 0.5 + 0.5).clamp(0, 1)
                save_jpeg(fake, os.path.join(reju_dir, img_name), OUTPUT_JPEG_QUALITY)

            del model, checkpoint
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        acc_a, conf_a = eval_resnet_folder(aging_dir, young_files, classifier, cls_transform, 0, device)
        acc_r, conf_r = eval_resnet_folder(reju_dir, senes_files, classifier, cls_transform, 1, device)
        total_n = len(young_files) + len(senes_files)
        overall_acc = (acc_a * len(young_files) + acc_r * len(senes_files)) / total_n
        overall_conf = (conf_a * len(young_files) + conf_r * len(senes_files)) / total_n

        aging_mean_p = eval_passage_folder(aging_dir, young_files, clock_model, clock_meta, device)
        reju_mean_p = eval_passage_folder(reju_dir, senes_files, clock_model, clock_meta, device)
        aging_delta_p = float(aging_mean_p - real_young_mean_p)
        reju_delta_p = float(reju_mean_p - real_senes_mean_p)

        aging_gen_paths = [os.path.join(aging_dir, f) for f in young_files]
        reju_gen_paths = [os.path.join(reju_dir, f) for f in senes_files]
        mu_ga, sig_ga = fid_score.calculate_activation_statistics(
            aging_gen_paths, inc_model, batch_size=32, dims=2048, device=device, num_workers=0
        )
        mu_gr, sig_gr = fid_score.calculate_activation_statistics(
            reju_gen_paths, inc_model, batch_size=32, dims=2048, device=device, num_workers=0
        )
        fid_a = float(fid_score.calculate_frechet_distance(mu_ga, sig_ga, mu_senes, sig_senes))
        fid_r = float(fid_score.calculate_frechet_distance(mu_gr, sig_gr, mu_young, sig_young))
        mean_fid = 0.5 * (fid_a + fid_r)

        rec = {
            "epoch": epoch,
            "aging_acc": float(acc_a),
            "aging_conf": float(conf_a),
            "aging_fid": fid_a,
            "aging_mean_passage": aging_mean_p,
            "aging_delta_p": aging_delta_p,
            "reju_acc": float(acc_r),
            "reju_conf": float(conf_r),
            "reju_fid": fid_r,
            "reju_mean_passage": reju_mean_p,
            "reju_delta_p": reju_delta_p,
            "overall_acc": float(overall_acc),
            "overall_conf": float(overall_conf),
            "mean_fid": mean_fid,
        }
        results.append(rec)
        print(
            f"Epoch {epoch:>3d} | Aging: ACC={acc_a:5.2f}% FID={fid_a:5.2f} dP={aging_delta_p:+5.2f} | "
            f"Reju: ACC={acc_r:5.2f}% FID={fid_r:5.2f} dP={reju_delta_p:+5.2f} | Overall ACC={overall_acc:5.2f}%"
        )

    picks, best_rec = {}, None
    if args.split == "val":  # shared 1-SE rule (src/evaluation/selection_1se.py), identical for all four models
        from src.evaluation import selection_1se as S1
        best_epoch, picks = S1.epoch_selection(
            results, lambda r: (os.path.join(output_base, f"epoch_{r['epoch']}", "aging"),
                                os.path.join(output_base, f"epoch_{r['epoch']}", "rejuvenation")), "cyclegan_v2_sweep")
        S1.write_sensitivity("cyclegan_v2_sweep", picks)
        selection_rule = S1.rule_text("epoch")
        best_rec = next((r for r in results if r["epoch"] == best_epoch), None)
    if best_rec is None:
        best_rec, selection_rule = select_best_epoch(results)
        selection_rule += " (NOT the paper rule: the 1-SE selection runs on the val split only)"
    best_epoch = best_rec["epoch"]

    payload = {
        "split": args.split,
        "best_epoch": best_epoch,
        "best_epoch_0se": picks.get("k0"),
        "best_epoch_2se": picks.get("k2"),
        "selection_rule": selection_rule,
        "real_input_passages": {
            "young_mean_p": real_young_mean_p,
            "senescent_mean_p": real_senes_mean_p,
        },
        "best_record": best_rec,
        "results": results,
    }
    json_path = os.path.join(output_base, "cyclegan_v2_val_sweep_metrics.json")
    csv_path = os.path.join(output_base, "cyclegan_v2_val_sweep_metrics.csv")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    pd.DataFrame(results).to_csv(csv_path, index=False)

    print(f"\n{'=' * 95}")
    print(f"{'Ep':>4} | {'Age ACC':>8} {'Age FID':>8} {'Age dP':>8} | {'Rej ACC':>8} {'Rej FID':>8} {'Rej dP':>8} | {'All ACC':>8} {'Mean FID':>8}")
    print("-" * 95)
    for r in results:
        mark = " *" if r["epoch"] == best_epoch else ""
        print(
            f"{r['epoch']:>4} | {r['aging_acc']:>7.2f}% {r['aging_fid']:>8.2f} {r['aging_delta_p']:>+8.2f} | "
            f"{r['reju_acc']:>7.2f}% {r['reju_fid']:>8.2f} {r['reju_delta_p']:>+8.2f} | "
            f"{r['overall_acc']:>7.2f}% {r['mean_fid']:>8.2f}{mark}"
        )
    print(f"\n[BEST EPOCH] Epoch {best_epoch} ({selection_rule})")
    print(f"[OK] Saved JSON -> {json_path}")
    print(f"[OK] Saved CSV  -> {csv_path}")


if __name__ == "__main__":
    main()
