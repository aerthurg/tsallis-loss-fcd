"""Shared setup for the tests.

Makes the stage folders importable (their names start with a digit, so they cannot be
packages) and provides the paths of the data that two of the tests read.
"""
import os
import sys
from pathlib import Path

import pytest

PIPELINE = Path(__file__).resolve().parents[1]
ROOT = PIPELINE.parent
for folder in ("extras", "2_training", "3_evaluation"):
    sys.path.insert(0, str(PIPELINE / folder))


@pytest.fixture(scope="session")
def cohort_dir():
    return ROOT / "config" / "cohort"


def _labels(dataset):
    raw = Path(os.environ.get("nnUNet_raw", ROOT / "nnunet" / "raw"))
    labels = raw / dataset / "labelsTr"
    if not labels.is_dir():
        pytest.skip(f"needs the preprocessed labels in {labels} (run stage 1 first)")
    return str(labels)


@pytest.fixture(scope="session")
def bonn_labels():
    return _labels("Dataset501_BonnFCD")


@pytest.fixture(scope="session")
def ideas_labels():
    return _labels("Dataset502_IDEAS")


class Checks:
    """Collects named checks and fails once, listing every check that did not hold."""

    def __init__(self):
        self.results = {}

    def __call__(self, name, ok, detail=""):
        self.results[name] = bool(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))

    def assert_all(self):
        failed = [name for name, ok in self.results.items() if not ok]
        assert not failed, f"{len(failed)} of {len(self.results)} checks failed: {failed}"


@pytest.fixture
def chk():
    return Checks()
