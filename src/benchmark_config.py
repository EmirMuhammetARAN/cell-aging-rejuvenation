"""Single source of truth for the LDM checkpoints / v16 targets used by the frozen test benchmark.

All values were selected on the VALIDATION split only, with the rule shared by all four models
(min mean FID among epochs with overall acc >= 75 and both directions >= 60):
  * v12 epoch 275 (= LDPIPS fine-tune epoch 25)  -> results/generated/ldm_val_sweep_matched
  * v16 target passages (aging P15.5, rejuv P6.5) -> results/generated/v16_target_val_sweep
    (per direction: min FID vs val target with target-class acc >= 60)
  * v16 epoch 120 at those targets                -> results/generated/ldm_val_sweep_v16_target_selected
Strength / CFG / DDIM steps are identical for v12 and v16 (aging 0.75/4.0, rejuv 0.65/3.5, 100).
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CK = os.path.join(ROOT, "checkpoints", "ldm")

V12_EPOCH = 275
V12_CKPT = os.path.join(_CK, "checkpoint_v12_v5_data_lpips_epoch_25.pt")
V16_EPOCH = 120
V16_CKPT = os.path.join(_CK, "checkpoint_v16_stage2_msc_epoch_120.pt")
V16_AGING_P = 15.5
V16_REJUV_P = 6.5

AGING_STRENGTH, AGING_CFG = 0.75, 4.0
REJUV_STRENGTH, REJUV_CFG = 0.65, 3.5
DDIM_STEPS = 100

# Folder names of the regenerated v16 test outputs (seed-specific)
V16_RUN = "selected_seed{seed}"
