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
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(ROOT, "results", "pipeline_state")
PY = sys.executable
MRCNN_PY = os.path.join(ROOT, "venv_mrcnn", "Scripts", "python.exe")
sys.path.insert(0, ROOT)
from src import benchmark_config as BC  # noqa: E402


def _freeze_epochs(v12_epoch, v12_ckpt, v16_epoch, v16_ckpt):
    """Write the val-selected LDM epochs/checkpoints into src/benchmark_config.py (git diff shows the change)."""
    import importlib
    import re
    path = os.path.join(ROOT, "src", "benchmark_config.py")
    s = open(path, encoding="utf-8").read()
    for pat, new in [(r"^V12_EPOCH = .*$", f"V12_EPOCH = {int(v12_epoch)}"),
                     (r"^V12_CKPT = .*$", f'V12_CKPT = os.path.join(_CK, "{v12_ckpt}")'),
                     (r"^V16_EPOCH = .*$", f"V16_EPOCH = {int(v16_epoch)}"),
                     (r"^V16_CKPT = .*$", f'V16_CKPT = os.path.join(_CK, "{v16_ckpt}")')]:
        s, n = re.subn(pat, new, s, count=1, flags=re.M)
        assert n == 1, pat
    open(path, "w", encoding="utf-8").write(s)
    importlib.reload(BC)


def check_ldm_selection():
    """Freeze the val-selected (1-SE) LDM epochs into src/benchmark_config.py and verify the v16 targets.

    The v16 target passages feed the v16 epoch sweep itself, so a target mismatch stops the run (that sweep
    must be redone). Epochs are written into benchmark_config.py automatically, then everything is re-checked.
    """
    gen = os.path.join(ROOT, "results", "generated")
    v12 = json.load(open(os.path.join(gen, "ldm_val_sweep_matched", "ldm_val_sweep_metrics.json"), encoding="utf-8"))
    tgt = json.load(open(os.path.join(gen, "v16_target_val_sweep", "v16_target_sweep_best_model_v16_stage2_msc.json"),
                         encoding="utf-8"))
    v16 = json.load(open(os.path.join(gen, "ldm_val_sweep_v16_target_selected", "ldm_val_sweep_metrics.json"),
                         encoding="utf-8"))
    sel = {"v12_epoch": v12["best_epoch"]["ldm_v12"], "v16_aging_p": tgt["best_target_passage"]["aging"],
           "v16_rejuv_p": tgt["best_target_passage"]["rejuv"], "v16_epoch": v16["best_epoch"]["ldm_v16"]}
    swept = v16.get("v16_target_passages", {})
    print(f"    val-selected: {sel} | v16 epoch sweep ran at {swept}")
    if None in sel.values():
        print("    [STOP] a selection is missing (no admissible candidate?) -> inspect the sweep JSONs.")
        return False
    if (sel["v16_aging_p"], sel["v16_rejuv_p"]) != (BC.V16_AGING_P, BC.V16_REJUV_P) or \
            (swept.get("aging"), swept.get("reju")) != (BC.V16_AGING_P, BC.V16_REJUV_P):
        print("    [STOP] v16 target passages differ between target selection, epoch sweep and benchmark_config.py"
              " -> set the targets in benchmark_config.py and redo v16_epoch_select_val.")
        return False
    if (sel["v12_epoch"], sel["v16_epoch"]) != (BC.V12_EPOCH, BC.V16_EPOCH):
        ck = lambda d, fam, ep: next(r["ckpt"] for r in d["results"] if r["model"] == fam and int(r["epoch"]) == int(ep))
        _freeze_epochs(sel["v12_epoch"], ck(v12, "ldm_v12", sel["v12_epoch"]),
                       sel["v16_epoch"], ck(v16, "ldm_v16", sel["v16_epoch"]))
        print(f"    [freeze] benchmark_config.py updated: v12 epoch {BC.V12_EPOCH} ({os.path.basename(BC.V12_CKPT)}), "
              f"v16 epoch {BC.V16_EPOCH} ({os.path.basename(BC.V16_CKPT)})")
    cfg = {"v12_epoch": BC.V12_EPOCH, "v16_aging_p": BC.V16_AGING_P, "v16_rejuv_p": BC.V16_REJUV_P,
           "v16_epoch": BC.V16_EPOCH}
    print(f"    benchmark_config: {cfg}")
    return sel == cfg and os.path.exists(BC.V12_CKPT) and os.path.exists(BC.V16_CKPT)


V16_TRAIN = "src/training/ldm/train_v16_stage2_msc.py"
V16_PHASE = ["--label_scheme", "phase_aligned", "--exp_name", "v16_stage2_msc_phase"]
VRAM_LIMIT_GB = 10.0  # 12 GB card; above ~10 GB Windows (WDDM) spills to system RAM and jobs slow down 30-50x


def _run_logged(name, cmd):
    with open(os.path.join(STATE, f"{name}.log"), "a", encoding="utf-8") as lf:
        return subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode == 0


def _vram_gate(name, cmds, extra=None):
    """Run smoke commands one after another ALONE on the GPU before a long job. Peak = max(torch peak reserved printed
    by each smoke as '[SMOKE] ... peak reserved X GB', nvidia-smi whole-card use polled every second). Fails (and the
    pipeline stops) if a command fails or either peak exceeds VRAM_LIMIT_GB. `extra(out)` may add fields to the record."""
    log = os.path.join(STATE, f"{name}.log")
    smi_peak, rcs = 0.0, []
    start = os.path.getsize(log) if os.path.exists(log) else 0  # the log is appended: parse only this run
    with open(log, "a", encoding="utf-8") as lf:
        for cmd in cmds:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True).stdout.split()
                if q:
                    smi_peak = max(smi_peak, float(q[0]) / 1024)
                time.sleep(1)
            rcs.append(proc.returncode)
            if proc.returncode != 0:
                break
    with open(log, "rb") as f:
        f.seek(start)
        out = f.read().decode("utf-8", errors="replace")
    torch_peak = max([float(x) for x in re.findall(r"\[SMOKE\].*?peak reserved ([0-9.]+) GB", out)] or [float("nan")])
    ok = len(rcs) == len(cmds) and all(rc == 0 for rc in rcs) and torch_peak <= VRAM_LIMIT_GB and smi_peak <= VRAM_LIMIT_GB
    rec = {"torch_peak_reserved_gb": torch_peak, "nvidia_smi_peak_gb": round(smi_peak, 2), "limit_gb": VRAM_LIMIT_GB,
           "returncodes": rcs, "ok": ok, "time": datetime.datetime.now().isoformat()}
    if ok and extra is not None:
        rec.update(extra(out))
    json.dump(rec, open(os.path.join(STATE, f"{name}.json"), "w"), indent=2)
    print(f"    VRAM gate: {rec}")
    return ok


def v16_phase_vram_gate():
    """Measure before the long pilot: 4 Stage 2 training micro-batches at batch 4 (512 px) + one val pass + the
    visual sweep, alone on the GPU."""
    return _vram_gate("v16_phase_pilot_vram_gate", [[PY, "-u", V16_TRAIN, "--smoke", "4"] + V16_PHASE[:2]])


# ---- A: VAE decoder pilot (PROJE_GUNLUGU 12.17; recipe and decision rule written before any result)
DEC_TRAIN = "src/training/vae/train_vae_decoder.py"
DEC_EVAL = [PY, "-u", "src/evaluation/vae_decoder_pilot.py"]
DEC_STEPS_MAX, DEC_SAVE_EVERY, DEC_HOURS_PER_ARM = 15000, 2500, 3.5


def _decoder_steps_from_smoke(out):
    """Pre-registered (12.17): 15000 steps, reduced (in multiples of the 2500-step snapshot interval, at least 5000)
    if the measured GAN-arm speed would need more than ~3.5 h per arm. Same number for both arms."""
    sec = float(re.findall(r"\[SMOKE\] variant=gan.*?time/step=([0-9.]+)s", out)[-1])
    fit = int(DEC_HOURS_PER_ARM * 3600 / max(sec, 1e-6)) // DEC_SAVE_EVERY * DEC_SAVE_EVERY
    steps = max(2 * DEC_SAVE_EVERY, min(DEC_STEPS_MAX, fit))
    return {"gan_sec_per_step": sec, "train_steps": steps, "est_hours_per_arm": round(steps * sec / 3600, 2)}


def decoder_vram_gate():
    """Before the decoder runs: 6 steps of the GAN arm (largest: decoder + LPIPS + PatchGAN, discriminator on from
    step 0) + one 512 px val decode, then the evaluation paths (val latents, reconstruction, classifier, LPIPS, one
    v16 translation batch + decode), alone on the GPU. Also fixes the step count from the measured speed."""
    return _vram_gate("decoder_vram_gate", [[PY, "-u", DEC_TRAIN, "--variant", "gan", "--smoke", "6"],
                                            DEC_EVAL + ["smoke"]], extra=_decoder_steps_from_smoke)


DOSE = "src/inference/ldm/eval_v16_dose_response.py"


def v16_dose_response_vram_gate():
    """Before the dose-response test: one batch of 4 val crops for the first target of each direction."""
    return _vram_gate("v16_dose_response_vram_gate", [[PY, "-u", DOSE, "--smoke"]])


def decoder_train(variant):
    def run():
        steps = json.load(open(os.path.join(STATE, "decoder_vram_gate.json"), encoding="utf-8"))["train_steps"]
        print(f"    decoder {variant}: {steps} steps")
        return _run_logged(f"decoder_train_{variant}", [PY, "-u", DEC_TRAIN, "--variant", variant, "--steps", str(steps)])
    return run


PILOT = os.path.join(ROOT, "results", "v16_label_pilot")
DECIDE = [PY, "-u", "src/evaluation/v16_label_pilot_decision.py"]
SWEEP_T = [PY, "-u", "src/inference/ldm/sweep_v16_target_val.py"]


def _pilot_json(*parts):
    return json.load(open(os.path.join(PILOT, *parts), encoding="utf-8"))


def _if_pilot_adopted(name, cmd):
    """Run-to-run control steps run only if the pre-registered rule adopted the new labels (otherwise nothing changes,
    so the control is not needed and the GPU moves straight on to the ablation)."""
    if not _pilot_json("decision.json")["adopt_phase_aligned"]:
        print(f"    {name}: pilot did not adopt phase_aligned labels -> control not needed, skipped")
        return True
    return _run_logged(name, cmd)


def v16_phase_control_train():  # legacy labels, identical recipe and seed, stop at epoch 45 (~10 h)
    return _if_pilot_adopted("v16_phase_control_train", [PY, "-u", V16_TRAIN, "--exp_name", "v16_stage2_msc_repeat",
                                                         "--stop_after_epoch", "45"])


def v16_phase_control_targets():
    return _if_pilot_adopted("v16_phase_control_targets", SWEEP_T + [
        "--ckpt", "checkpoint_v16_stage2_msc_repeat_epoch_45.pt", "--label_scheme", "legacy", "--no_sensitivity"])


def v16_phase_control_decide():
    ok = _if_pilot_adopted("v16_phase_control_decide", DECIDE + [
        "--old", "checkpoint_v16_stage2_msc_epoch_45:legacy", "--new", "checkpoint_v16_stage2_msc_repeat_epoch_45:legacy",
        "--out_sub", "control"])
    return ok and _run_logged("v16_phase_control_decide", DECIDE + ["--finalize"])


def v16_final_scheme():
    return _pilot_json("final.json")["final_label_scheme"]


def v16_phase_resume_if_adopted():
    """Final decision phase_aligned -> continue the SAME pilot run to epoch 150 (same cosine schedule, ~23-24 h).
    Otherwise the legacy labels stay and there is nothing to run."""
    final = _pilot_json("final.json")
    print(f"    final label scheme: {final['final_label_scheme']} ({final['reason']})")
    if final["final_label_scheme"] != "phase_aligned":
        return True
    return _run_logged("v16_phase_resume_150", [PY, "-u", V16_TRAIN] + V16_PHASE)


def ablation_noprior_train():
    """No-fibroblast-prior ablation (~33 h, resumes from its last checkpoint) with the FINAL label scheme, so the
    'with vs without prior' comparison uses the same labels as the paper's v16."""
    scheme = v16_final_scheme()
    exp = "v16_stage2_msc_noprior" if scheme == "legacy" else "v16_stage2_msc_phase_noprior"
    print(f"    ablation: --label_scheme {scheme} --exp_name {exp}")
    return _run_logged("ablation_noprior_train", [PY, "-u", V16_TRAIN, "--base_ckpt", "none", "--exp_name", exp,
                                                  "--label_scheme", scheme])


V16_SEL = ["--families", "ldm_v16", "--v16_aging_p", str(BC.V16_AGING_P), "--v16_rejuv_p", str(BC.V16_REJUV_P),
           "--out_name", "ldm_val_sweep_v16_target_selected"]
LDM5 = "src/inference/ldm/eval_v12_v16_5seed_paired.py"

STEPS = [
    ("cut_val_sweep_fp32", [PY, "-u", "src/inference/cut/sweep_epochs.py", "--split", "val", "--force"]),
    ("cyclegan_val_sweep_fp32", [PY, "-u", "src/inference/cyclegan/sweep_epochs_v2.py", "--split", "val", "--force"]),
    ("cut_select_1se", [PY, "-u", "-m", "src.evaluation.selection_1se", "cut"]),
    ("cyclegan_select_1se", [PY, "-u", "-m", "src.evaluation.selection_1se", "cyclegan"]),
    ("gan_5seed_test_fp32", [PY, "-u", "src/inference/seed_sweep_gans.py", "--models", "auto", "--force_regen"]),
    ("ldm_val_sweep_matched", [PY, "-u", "src/inference/ldm/sweep_ldm_val.py", "--families", "ldm_v12"]),  # resumable
    ("diagnose_v16_val", [PY, "-u", "src/evaluation/diagnose_v16_val.py"]),
    ("v16_target_select_val", [PY, "-u", "src/inference/ldm/sweep_v16_target_val.py"]),
    ("v16_target_select_1se", [PY, "-u", "-m", "src.evaluation.selection_1se", "v16_target"]),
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
    # Judge sensitivity: same ResNet-18 recipe on the 923 expert-annotated crops only (no Mask R-CNN pseudo-labels).
    # Smoke test 2026-12-02: batch 64 @ 512 px -> peak reserved 5.02 GB (eval: 1.00 GB).
    ("judge_gold_only_train", [PY, "-u", "src/training/classifier/train_classifier_v2_5_resnet.py", "--gold_only",
                               "--save_path", os.path.join(ROOT, "checkpoints", "classifier",
                                                           "classifier_v2_5_resnet_goldonly.pth")]),
    ("judge_gold_only_eval", [PY, "-u", "src/evaluation/judge_gold_only_check.py", "--seed", "2026"]),
    # ---- B: label-scheme pilot (PROJE_GUNLUGU 12.10). Senescent MSC labels P8.5-20 (fibroblast intermediate phase)
    # vs P20-42 (fibroblast senescent phase); same recipe, compared at epoch 45 on VAL with a pre-registered rule.
    ("v16_phase_pilot_vram_gate", v16_phase_vram_gate),
    ("v16_phase_pilot_train", [PY, "-u", V16_TRAIN] + V16_PHASE + ["--stop_after_epoch", "45"]),  # resumable
    ("v16_phase_pilot_targets_legacy", SWEEP_T + ["--ckpt", "checkpoint_v16_stage2_msc_epoch_45.pt",
                                                  "--label_scheme", "legacy", "--no_sensitivity"]),
    ("v16_phase_pilot_targets_phase", SWEEP_T + ["--ckpt", "checkpoint_v16_stage2_msc_phase_epoch_45.pt",
                                                 "--label_scheme", "phase_aligned", "--no_sensitivity"]),
    ("v16_phase_pilot_decide", DECIDE),
    # run-to-run control: only if the pilot adopted the new labels (legacy repeat to epoch 45, ~11.5 h with its sweep)
    ("v16_phase_control_train", v16_phase_control_train),
    ("v16_phase_control_targets", v16_phase_control_targets),
    ("v16_phase_control_decide", v16_phase_control_decide),  # -> results/v16_label_pilot/final.json
    ("v16_phase_resume_if_adopted", v16_phase_resume_if_adopted),  # ~23 h only if the final scheme is phase_aligned
    ("ablation_noprior_train", ablation_noprior_train),  # final label scheme; resumes from its last checkpoint
    # ---- A: VAE decoder pilot (12.17). Order relative to the ablation: user's decision of 2 Dec (ablation first);
    # both are resumable, so these steps can be moved before the ablation without losing work.
    ("decoder_vram_gate", decoder_vram_gate),
    ("decoder_train_l1lpips", decoder_train("l1lpips")),  # resumable
    ("decoder_train_gan", decoder_train("gan")),  # resumable
    ("decoder_select_l1lpips", DEC_EVAL + ["select", "--variant", "l1lpips"]),
    ("decoder_select_gan", DEC_EVAL + ["select", "--variant", "gan"]),
    ("decoder_decide", DEC_EVAL + ["decide"]),
    ("decoder_downstream_val", DEC_EVAL + ["downstream"]),  # secondary: does the decoder change v12/v16 val dP?
    # ---- final round (12.19 / 12.21): uses benchmark_config.VAE_DECODER and OUTPUT_JPEG_QUALITY.
    # v16_dose_response_test is held (.hold) until the decoder and output-format decisions are made.
    ("v16_dose_response_vram_gate", v16_dose_response_vram_gate),
    ("v16_dose_response_test", [PY, "-u", DOSE]),  # pre-registered grid, nothing selected; resumable per target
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
        hold = os.path.join(STATE, f"{name}.hold")
        if os.path.exists(hold):  # a decision is pending; delete the .hold file to release the step
            print(f"[hold] {name}: {open(hold, encoding='utf-8').read().strip()[:200]}")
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
