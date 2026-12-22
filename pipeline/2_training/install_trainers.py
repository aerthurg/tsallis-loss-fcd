#!/usr/bin/env python
"""Install the Tsallis trainers where nnU-Net can discover them, and prove discovery works.

nnU-Net v2 resolves `-tr <name>` with recursive_find_python_class over the installed
nnunetv2/training/nnUNetTrainer tree, so a trainer sitting in the job directory is invisible
to nnUNetv2_train no matter what is on PYTHONPATH. The module is copied into
.../nnUNetTrainer/variants/ and every arm is then resolved by name before any GPU time is
spent discovering a typo.
"""
import os, shutil, sys
import nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

root = os.path.join(os.path.dirname(nnunetv2.__file__), "training", "nnUNetTrainer")
# The sampler must land first: nnunet_tsallis_loss imports it by installed path.
# nnunet_posthoc_trainers.py holds the seeded, 200-epoch and fold-1 trainers of the post hoc runs.
for mod in ("nnunet_balanced_sampler.py", "nnunet_masked_dice.py", "nnunet_tsallis_loss.py",
            "nnunet_posthoc_trainers.py"):
    dst = os.path.join(root, "variants", mod)
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), mod), dst)
    print("installed ->", dst)

ARMS = ["nnUNetTrainer",
        "nnUNetTrainerTsallis_q10", "nnUNetTrainerTsallis_q07", "nnUNetTrainerTsallis_q05",
        "nnUNetTrainerTsallis_q03", "nnUNetTrainerTsallis_q15",
        "nnUNetTrainerTsallis_q10_1ep", "nnUNetTrainerTsallis_q05_1ep",
        "nnUNetTrainerTsallis_q10_250", "nnUNetTrainerTsallis_q05_250",
        "nnUNetTrainer_1epoch", "nnUNetTrainer_250epochs", "nnUNetTrainer_500epochs",
        "nnUNetTrainerTsallis_q07_50", "nnUNetTrainerTsallis_q06_50",
        "nnUNetTrainerTsallis_q05_50",
        "nnUNetTrainerTsallis_q03_50",
        # Masked-Dice arms (candidate protocol amendment 3)
        "nnUNetTrainerMaskedDice",
        "nnUNetTrainerTsallisM_q10", "nnUNetTrainerTsallisM_q07",
        "nnUNetTrainerTsallisM_q05", "nnUNetTrainerTsallisM_q03",
        "nnUNetTrainerTsallisM_q15",
        "nnUNetTrainerTsallisM_q05_50", "nnUNetTrainerTsallisM_q03_50",
        # Balanced-composition arms (protocol amendment 3)
        "nnUNetTrainerBal",
        "nnUNetTrainerTsallisBal_q10", "nnUNetTrainerTsallisBal_q07",
        "nnUNetTrainerTsallisBal_q05", "nnUNetTrainerTsallisBal_q03",
        "nnUNetTrainerTsallisBal_q15",
        "nnUNetTrainerTsallisBal_q07_50", "nnUNetTrainerTsallisBal_q03_50"]

bad = []
for name in ARMS:
    cls = recursive_find_python_class(root, name, "nnunetv2.training.nnUNetTrainer")
    q = getattr(cls, "q", None) if cls else None
    ne = getattr(cls, "num_epochs", None) if cls else None
    print(f"  {name:34s} {'OK' if cls else 'NOT FOUND':10s} q={q} num_epochs={ne}")
    if cls is None:
        bad.append(name)
if bad:
    sys.exit(f"trainers not discoverable: {bad}")
print("all arms resolve")
