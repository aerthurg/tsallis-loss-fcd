"""Shared helpers for the analysis scripts: repository root and Wilson intervals."""
import argparse
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = "nnunet/res/Dataset501_BonnFCD"
Z = 1.959963984540054


def parser(doc):
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root (default: two levels above this folder)")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: where the file is kept in the repository)")
    return ap


def wilson(k, n):
    p = k / n
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return c - h, c + h
