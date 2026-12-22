"""Selection-logic tests for eval_phase1_screen.screen, on synthetic per-case frames.

These cover the rule, not the metrics: the primary false-positive ordering, the detection
guard, the stability check, exclusion of the two control arms and the no-eligible-arm fallback.
"""
import os

import numpy as np
import pandas as pd

import eval_phase1_screen as S

A, B, C, D, E, F = ("nnUNetTrainer", "nnUNetTrainerTsallis_q10", "nnUNetTrainerTsallis_q07",
                    "nnUNetTrainerTsallis_q05", "nnUNetTrainerTsallis_q03",
                    "nnUNetTrainerTsallis_q15")
GOOD = {A: (0.52, True), B: (0.52, True), C: (0.52, True), D: (0.52, True),
        E: (0.52, True), F: (0.52, True)}
SPEC = [(A, 4, 0.82), (B, 4, 0.82), (C, 3, 0.82), (D, 1, 0.82), (E, 2, 0.82), (F, 6, 0.82)]


def make(arm, fp, det_rate, n_fcd=17, n_hc=17, seed=0):
    r = np.random.default_rng(seed)
    k = int(round(det_rate * n_fcd))
    flags = [True] * k + [False] * (n_fcd - k)
    rows = [dict(arm=arm, case_id=f"F{i:02d}", group="fcd", fp_clusters=int(r.poisson(fp)),
                 fp_vol_mm3=100.0, detected=flags[i], dsc=0.5, precision=0.5, recall=0.5,
                 clean=np.nan) for i in range(n_fcd)]
    rows += [dict(arm=arm, case_id=f"H{i:02d}", group="hc", fp_clusters=int(r.poisson(fp)),
                  fp_vol_mm3=50.0, detected=np.nan, dsc=np.nan, precision=np.nan,
                  recall=np.nan, clean=False) for i in range(n_hc)]
    return pd.DataFrame(rows)


def frame(spec):
    return pd.concat([make(a, fp, d, seed=i) for i, (a, fp, d) in enumerate(spec)],
                     ignore_index=True)


def test_lowest_fp_eligible_arm_advances():
    _, winner = S.screen(frame(SPEC), GOOD)
    assert winner == D


def test_detection_guard_eliminates_lowest_fp_arm():
    df = frame([(A, 4, 0.82), (B, 4, 0.82), (C, 3, 0.82), (D, 1, 0.55), (E, 2, 0.82), (F, 6, 0.82)])
    s, winner = S.screen(df, GOOD)
    assert winner == E and not s[s.arm == D].iloc[0].guard_pass


def test_stability_check_eliminates_diverged_arm():
    bad = dict(GOOD); bad[D] = (0.40, True)                  # 0.40 against 0.52 = -23 %
    s, winner = S.screen(frame(SPEC), bad)
    assert winner == E and not s[s.arm == D].iloc[0].stability_pass


def test_non_finite_losses_eliminate_an_arm():
    bad = dict(GOOD); bad[D] = (0.52, False)
    s, winner = S.screen(frame(SPEC), bad)
    assert winner == E and not s[s.arm == D].iloc[0].stability_pass


def test_control_arms_are_excluded_from_selection():
    df = frame([(A, 4, 0.82), (B, 1, 0.82), (C, 3, 0.82), (D, 2, 0.82), (E, 5, 0.82), (F, 1, 0.82)])
    _, winner = S.screen(df, GOOD)
    assert winner == D


def test_no_eligible_arm_returns_none():
    df = frame([(A, 4, 0.82), (B, 4, 0.82), (C, 3, 0.40), (D, 1, 0.40), (E, 2, 0.40), (F, 6, 0.40)])
    _, winner = S.screen(df, GOOD)
    assert winner is None


def test_reference_arm_cannot_win_its_own_screening():
    df = frame([(A, 0.2, 0.82), (B, 4, 0.82), (C, 3, 0.82), (D, 2, 0.82), (E, 5, 0.82), (F, 6, 0.82)])
    s, winner = S.screen(df, GOOD)
    assert winner == D and not s[s.arm == A].iloc[0].eligible


# final_pseudo_dice parses a real nnU-Net log. The screen() tests above never touch it, which
# is how a crash on the first real invocation got through: `losses` held floats while the
# filter called .replace() on them. These cover the parser directly.
def write_log(dirpath, pdice_vals, loss_tokens):
    d = os.path.join(dirpath, "ARM__nnUNetPlans__3d_fullres", "fold_0")
    os.makedirs(d, exist_ok=True)
    lines = []
    for pv, lt in zip(pdice_vals, loss_tokens):
        lines.append(f"2026-01-01 00:00:00.000000: train_loss {lt} ")
        lines.append(f"2026-01-01 00:00:00.000000: Pseudo dice [np.float32({pv})] ")
    with open(os.path.join(d, "training_log_2026_01_01_00_00_00.txt"), "w") as f:
        f.write("\n".join(lines))


def test_final_pseudo_dice_reads_a_clean_log(tmp_path):
    write_log(tmp_path, [0.50, 0.52, 0.54], ["-0.30", "-0.31", "-0.32"])
    v, finite = S.final_pseudo_dice(str(tmp_path), "", "3d_fullres", "ARM", tail=2)
    assert np.isclose(v, 0.53) and finite


def test_nan_train_loss_marks_the_arm_non_finite(tmp_path):
    write_log(tmp_path, [0.50, 0.52, 0.54], ["-0.30", "nan", "-0.32"])
    v, finite = S.final_pseudo_dice(str(tmp_path), "", "3d_fullres", "ARM", tail=2)
    assert np.isclose(v, 0.53) and not finite


def test_inf_train_loss_marks_the_arm_non_finite(tmp_path):
    write_log(tmp_path, [0.50, 0.52, 0.54], ["-0.30", "-inf", "-0.32"])
    _, finite = S.final_pseudo_dice(str(tmp_path), "", "3d_fullres", "ARM", tail=2)
    assert not finite


def test_unparseable_token_is_skipped(tmp_path):
    write_log(tmp_path, [0.50, 0.52], ["-0.30", "???"])
    v, finite = S.final_pseudo_dice(str(tmp_path), "", "3d_fullres", "ARM", tail=2)
    assert np.isclose(v, 0.51) and finite


def test_missing_log_returns_nan_and_not_finite(tmp_path):
    os.makedirs(tmp_path / "EMPTY__nnUNetPlans__3d_fullres" / "fold_0")
    v, finite = S.final_pseudo_dice(str(tmp_path), "", "3d_fullres", "EMPTY")
    assert np.isnan(v) and not finite

