"""Resumable runner for the 2026-12 revision (FP32 GANs, matched LDM selection, independent stats, ablation).

Safe to stop at any time (laptop closed, moved, rebooted) and simply re-run:

    python -u src/run_revision_pipeline.py            # run / resume
    python -u src/run_revision_pipeline.py --status   # show which steps are done

Each step writes results/pipeline_state/<step>.done only after it finishes successfully, so an
interrupted step is re-run from scratch (steps that are not natively resumable use --force so
no stale fp16 images can survive). The long ablation training resumes from its own last checkpoint.
"""

import argparse
import ctypes
import datetime
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(ROOT, "results", "pipeline_state")
PY = sys.executable
MRCNN_PY = os.path.join(ROOT, "venv_mrcnn", "Scripts", "python.exe")
EXPECTED_LDM_EPOCHS = {"ldm_v12": 300, "ldm_v16": 150}  # checkpoints used by the frozen test benchmark


def check_ldm_epochs():
    p = os.path.join(ROOT, "results", "generated", "ldm_val_sweep_matched", "ldm_val_sweep_metrics.json")
    best = json.load(open(p, encoding="utf-8"))["best_epoch"]
    print(f"    selected by val rule: {best} | test benchmark uses: {EXPECTED_LDM_EPOCHS}")
    if best != EXPECTED_LDM_EPOCHS:
        print("    [STOP] Val rule selects different LDM epochs -> regenerate 5-seed LDM test outputs for those "
              "epochs before continuing (see README, Fairness Protocol).")
        return False
    return True


STEPS = [
    ("cut_val_sweep_fp32", [PY, "-u", "src/inference/cut/sweep_epochs.py", "--split", "val", "--force"]),
    ("cyclegan_val_sweep_fp32", [PY, "-u", "src/inference/cyclegan/sweep_epochs_v2.py", "--split", "val", "--force"]),
    ("gan_5seed_test_fp32", [PY, "-u", "src/inference/seed_sweep_gans.py", "--models", "auto", "--force_regen"]),
    ("trajectory_stats_v16", [PY, "-u", "src/evaluation/trajectory_stats_v16.py"]),
    ("ldm_val_sweep_matched", [PY, "-u", "src/inference/ldm/sweep_ldm_val.py"]),  # natively resumable
    ("check_ldm_epochs", check_ldm_epochs),
    ("diagnose_v16_val", [PY, "-u", "src/evaluation/diagnose_v16_val.py"]),
    ("identity_control", [PY, "-u", "src/inference/identity_control_v5.py"]),
    ("mrcnn_cyclegan_fp32", [MRCNN_PY, "-u", "src/evaluation/mrcnn_mask_extractor.py", "--target", "cyclegan", "--force"]),
    ("mrcnn_cut_fp32", [MRCNN_PY, "-u", "src/evaluation/mrcnn_mask_extractor.py", "--target", "cut", "--force"]),
    ("table4_3", [PY, "-u", "src/inference/eval_table4_3.py", "--split", "test"]),
    ("shield1", [PY, "-u", "src/evaluation/shield1_morphometry.py", "--mode", "all"]),
    ("shield2", [PY, "-u", "src/evaluation/shield2_texture.py"]),
    ("shield3", [PY, "-u", "src/evaluation/shield3_layercam.py", "--target", "all"]),
    ("shield4", [PY, "-u", "src/evaluation/shield4_polarity.py"]),
    ("shield_panels", [PY, "-u", "src/evaluation/shield_panels.py"]),
    ("fov_morphometry", [PY, "-u", "src/evaluation/eval_fov_4model_v5.py"]),
    ("image_level_stats", [PY, "-u", "src/evaluation/image_level_stats_v5.py", "--seed", "2026", "--rescore"]),
    ("ablation_noprior_train", [PY, "-u", "src/training/ldm/train_v16_stage2_msc.py",
                                "--base_ckpt", "none", "--exp_name", "v16_stage2_msc_noprior"]),  # resumes from last ckpt
]


def keep_awake():
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000040)
        except Exception:
            pass


def marker(name):
    return os.path.join(STATE, f"{name}.done")


def main():
    ap = argparse.ArgumentParser(description="Resumable revision pipeline")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--only", nargs="+", help="run only these step names")
    ap.add_argument("--mark_done", nargs="+", help="mark steps as already completed (no execution)")
    ap.add_argument("--include_ablation", action="store_true",
                    help="also run the long no-prior ablation training (on hold until the v16 recipe is final)")
    args = ap.parse_args()
    os.makedirs(STATE, exist_ok=True)

    if args.mark_done:
        for n in args.mark_done:
            open(marker(n), "w").write(f"marked {datetime.datetime.now().isoformat()}\n")
        return
    if args.status:
        for n, _ in STEPS:
            print(f"[{'x' if os.path.exists(marker(n)) else ' '}] {n}")
        return

    keep_awake()
    os.chdir(ROOT)
    for name, cmd in STEPS:
        if args.only and name not in args.only:
            continue
        if name.startswith("ablation") and not (args.include_ablation or (args.only and name in args.only)):
            print(f"[hold] {name} (pass --include_ablation)")
            continue
        if os.path.exists(marker(name)):
            print(f"[skip] {name} (done)")
            continue
        print(f"\n[{datetime.datetime.now():%Y-%m-%d %H:%M}] >>> {name}", flush=True)
        if callable(cmd):
            ok = cmd()
        else:
            log = os.path.join(STATE, f"{name}.log")
            with open(log, "a", encoding="utf-8") as lf:
                ok = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode == 0
        if not ok:
            print(f"[FAIL/STOP] {name} -> see results/pipeline_state/{name}.log")
            sys.exit(1)
        open(marker(name), "w").write(f"done {datetime.datetime.now().isoformat()}\n")
        print(f"[ok] {name}")
    print("\nAll requested steps complete.")


if __name__ == "__main__":
    main()
