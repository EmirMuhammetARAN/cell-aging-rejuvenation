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
sys.path.insert(0, ROOT)
from src import benchmark_config as BC  # noqa: E402


def check_ldm_selection():
    """The frozen test benchmark must use exactly what the val rule selected (src/benchmark_config.py)."""
    gen = os.path.join(ROOT, "results", "generated")
    v12 = json.load(open(os.path.join(gen, "ldm_val_sweep_matched", "ldm_val_sweep_metrics.json"), encoding="utf-8"))
    tgt = json.load(open(os.path.join(gen, "v16_target_val_sweep", "v16_target_sweep_best_model_v16_stage2_msc.json"),
                         encoding="utf-8"))
    v16 = json.load(open(os.path.join(gen, "ldm_val_sweep_v16_target_selected", "ldm_val_sweep_metrics.json"),
                         encoding="utf-8"))
    sel = {"v12_epoch": v12["best_epoch"]["ldm_v12"], "v16_aging_p": tgt["best_target_passage"]["aging"],
           "v16_rejuv_p": tgt["best_target_passage"]["rejuv"], "v16_epoch": v16["best_epoch"]["ldm_v16"]}
    cfg = {"v12_epoch": BC.V12_EPOCH, "v16_aging_p": BC.V16_AGING_P, "v16_rejuv_p": BC.V16_REJUV_P,
           "v16_epoch": BC.V16_EPOCH}
    print(f"    val-selected: {sel}")
    print(f"    benchmark_config: {cfg}")
    if sel != cfg:
        print("    [STOP] benchmark_config.py does not match the val selection -> update it, then regenerate LDM outputs.")
        return False
    return True


V16_SEL = ["--families", "ldm_v16", "--v16_aging_p", str(BC.V16_AGING_P), "--v16_rejuv_p", str(BC.V16_REJUV_P),
           "--out_name", "ldm_val_sweep_v16_target_selected"]
LDM5 = "src/inference/ldm/eval_v12_v16_5seed_paired.py"

STEPS = [
    ("cut_val_sweep_fp32", [PY, "-u", "src/inference/cut/sweep_epochs.py", "--split", "val", "--force"]),
    ("cyclegan_val_sweep_fp32", [PY, "-u", "src/inference/cyclegan/sweep_epochs_v2.py", "--split", "val", "--force"]),
    ("gan_5seed_test_fp32", [PY, "-u", "src/inference/seed_sweep_gans.py", "--models", "auto", "--force_regen"]),
    ("ldm_val_sweep_matched", [PY, "-u", "src/inference/ldm/sweep_ldm_val.py"]),  # natively resumable
    ("diagnose_v16_val", [PY, "-u", "src/evaluation/diagnose_v16_val.py"]),
    ("v16_target_select_val", [PY, "-u", "src/inference/ldm/sweep_v16_target_val.py"]),
    ("v16_epoch_select_val", [PY, "-u", "src/inference/ldm/sweep_ldm_val.py"] + V16_SEL),
    ("check_ldm_selection", check_ldm_selection),
    ("ldm_5seed_test_v12", [PY, "-u", LDM5, "--phase", "v12"]),  # regenerates when ckpt sha differs
    ("ldm_5seed_test_v16", [PY, "-u", LDM5, "--phase", "v16"]),  # resumable per seed/direction
    ("ldm_traj_controls_v16", [PY, "-u", LDM5, "--phase", "ablation"]),
    ("trajectory_stats_v16", [PY, "-u", "src/evaluation/trajectory_stats_v16.py"]),
    ("identity_control", [PY, "-u", "src/inference/identity_control_v5.py"]),
    ("mrcnn_cyclegan_fp32", [MRCNN_PY, "-u", "src/evaluation/mrcnn_mask_extractor.py", "--target", "cyclegan", "--force"]),
    ("mrcnn_cut_fp32", [MRCNN_PY, "-u", "src/evaluation/mrcnn_mask_extractor.py", "--target", "cut", "--force"]),
    ("mrcnn_ldm_v12", [MRCNN_PY, "-u", "src/evaluation/mrcnn_mask_extractor.py", "--target", "ldm_v12", "--force"]),
    ("mrcnn_ldm_v16", [MRCNN_PY, "-u", "src/evaluation/mrcnn_mask_extractor.py", "--target", "ldm_v16", "--force"]),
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
