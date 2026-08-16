from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "src"))

from arce_release.metrics import binary_metrics, choose_f1_threshold


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate binary CORE predictions.")
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    with args.predictions.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    target = np.asarray([int(row["y_true"]) for row in rows], dtype=np.int64)
    score = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    threshold = args.threshold if args.threshold is not None else choose_f1_threshold(target, score)
    print(json.dumps(binary_metrics(target, score, threshold), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
