"""Create a deterministic, leakage-free KepID train/validation/test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _contains_both_classes(labels: np.ndarray, indices: np.ndarray) -> bool:
    return set(np.unique(labels[indices]).tolist()) == {0, 1}


def create_group_split(
    kepids: np.ndarray, labels: np.ndarray, *, seed: int = 42,
    val_size: float = 0.15, test_size: float = 0.15, max_attempts: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kepids, labels = np.asarray(kepids), np.asarray(labels)
    if len(kepids) != len(labels) or len(kepids) == 0:
        raise ValueError("kepids and labels must be non-empty and aligned")
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("Dataset must contain both binary classes")
    indices = np.arange(len(labels))
    for offset in range(max_attempts):
        trial_seed = seed + offset
        first = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=trial_seed)
        train_val, test = next(first.split(indices, labels, groups=kepids))
        relative_val = val_size / (1.0 - test_size)
        second = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=trial_seed)
        train_rel, val_rel = next(second.split(train_val, labels[train_val], groups=kepids[train_val]))
        train, val = train_val[train_rel], train_val[val_rel]
        groups = [set(kepids[part].tolist()) for part in (train, val, test)]
        disjoint = not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        if disjoint and all(_contains_both_classes(labels, part) for part in (train, val, test)):
            return train, val, test
    raise RuntimeError(f"Could not produce three class-complete group splits in {max_attempts} attempts")


def write_split(
    processed_dir: Path, *, seed: int = 42, val_size: float = 0.15,
    test_size: float = 0.15, force: bool = False,
) -> Path:
    processed_dir = Path(processed_dir)
    kepids = np.load(processed_dir / "kepids.npy")
    labels = np.load(processed_dir / "labels.npy")
    output = processed_dir / f"split_seed{seed}.npz"
    if output.exists() and not force:
        raise FileExistsError(f"Split already exists: {output}; pass --force")
    train, val, test = create_group_split(
        kepids, labels, seed=seed, val_size=val_size, test_size=test_size
    )
    np.savez(
        output, train_idx=train, val_idx=val, test_idx=test,
        train_kepids=kepids[train], val_kepids=kepids[val], test_kepids=kepids[test],
    )
    rows = []
    for name, part in (("train", train), ("validation", val), ("test", test)):
        rows.append({
            "partition": name, "events": len(part), "unique_stars": len(np.unique(kepids[part])),
            "planet_candidates": int((labels[part] == 1).sum()),
            "false_positives": int((labels[part] == 0).sum()),
        })
    pd.DataFrame(rows).to_csv(processed_dir / f"split_seed{seed}_summary.csv", index=False)
    (processed_dir / f"split_seed{seed}_provenance.json").write_text(json.dumps({
        "seed": seed, "val_size": val_size, "test_size": test_size,
        "events": len(labels), "unique_stars": int(len(np.unique(kepids))),
    }, indent=2) + "\n")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data" / "processed" / "dr25_final")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = write_split(
        args.processed_dir, seed=args.seed, val_size=args.val_size,
        test_size=args.test_size, force=args.force,
    )
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
