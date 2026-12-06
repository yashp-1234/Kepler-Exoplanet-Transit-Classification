# ============================================================
# dataset.py
# PyTorch Dataset classes for all three model approaches.
# ============================================================

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from typing import Optional, Tuple, Dict, Union


class ExoplanetDataset(Dataset):
    """
    Base Dataset for Approach 0, 1 & 2: dual-view (global + local).
    Optionally applies augmentation during training.
    """

    def __init__(
        self,
        global_views:  np.ndarray,   # (N, 2001)
        local_views:   np.ndarray,   # (N, 201)
        labels:        np.ndarray,   # (N,)
        augment:       bool = False,
    ):
        self.global_views = torch.from_numpy(global_views).float().unsqueeze(1)  # (N,1,2001)
        self.local_views  = torch.from_numpy(local_views).float().unsqueeze(1)   # (N,1,201)
        self.labels       = torch.from_numpy(labels).long()
        self.augment      = augment

    def __len__(self) -> int:
        return len(self.labels)

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        """Small additive Gaussian noise only (no independent cyclic shifts)."""
        return x + torch.randn_like(x) * 0.01

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        gv = self.global_views[idx]
        lv = self.local_views[idx]
        if self.augment:
            gv = self._augment(gv)
            lv = self._augment(lv)
        return {
            "global_view": gv,
            "local_view":  lv,
            "label":       self.labels[idx],
        }


class MultiDiagnosticDataset(Dataset):
    """
    Extended Dataset for Approach 3: all six input branches.
    """

    def __init__(
        self,
        global_views:    np.ndarray,   # (N, 2001)
        local_views:     np.ndarray,   # (N, 201)
        secondary_views: np.ndarray,   # (N, 201)
        odd_views:       np.ndarray,   # (N, 201)
        even_views:      np.ndarray,   # (N, 201)
        scalar_features: np.ndarray,   # (N, D_scalar)
        labels:          np.ndarray,   # (N,)
        augment:         bool = False,
    ):
        def _to_tensor(arr, length):
            t = torch.from_numpy(arr).float()
            if t.dim() == 1:
                t = t.unsqueeze(0).unsqueeze(0)
            else:
                t = t.unsqueeze(1)  # (N,1,L)
            return t

        self.global_views    = torch.from_numpy(global_views).float().unsqueeze(1)
        self.local_views     = torch.from_numpy(local_views).float().unsqueeze(1)
        self.secondary_views = torch.from_numpy(secondary_views).float().unsqueeze(1)
        self.odd_views       = torch.from_numpy(odd_views).float().unsqueeze(1)
        self.even_views      = torch.from_numpy(even_views).float().unsqueeze(1)
        self.scalar_features = torch.from_numpy(scalar_features).float()
        self.labels          = torch.from_numpy(labels).long()
        self.augment         = augment

    def __len__(self) -> int:
        return len(self.labels)

    def _augment_1d(self, x: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(x) * 0.008
        return x + noise

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        gv   = self.global_views[idx]
        lv   = self.local_views[idx]
        sv   = self.secondary_views[idx]
        ov   = self.odd_views[idx]
        ev   = self.even_views[idx]
        sc   = self.scalar_features[idx]

        if self.augment:
            gv = self._augment_1d(gv)
            lv = self._augment_1d(lv)
            sv = self._augment_1d(sv)

        return {
            "global_view":    gv,
            "local_view":     lv,
            "secondary_view": sv,
            "odd_view":       ov,
            "even_view":      ev,
            "scalar_features": sc,
            "label":          self.labels[idx],
        }


CENTROID_ARRAYS = {
    "centroid_global_view": "centroid_global_views",
    "centroid_local_view": "centroid_local_views",
}


class ControlledViewDataset(Dataset):
    """All fixed-length views used by the controlled DR25 ablations.

    Centroid views are attached only when present in ``arrays``; callers pass
    them only for centroid variants so other variants draw exactly the same
    augmentation noise as before the centroid views existed.
    """

    def __init__(self, arrays: Dict[str, np.ndarray], labels: np.ndarray,
                 augment: bool = False):
        self.views = {
            "global_view": torch.from_numpy(arrays["global_views"]).float().unsqueeze(1),
            "local_view": torch.from_numpy(arrays["local_views"]).float().unsqueeze(1),
            "secondary_view": torch.from_numpy(arrays["secondary_views"]).float().unsqueeze(1),
            "odd_view": torch.from_numpy(arrays["odd_views"]).float().unsqueeze(1),
            "even_view": torch.from_numpy(arrays["even_views"]).float().unsqueeze(1),
        }
        for view_name, array_name in CENTROID_ARRAYS.items():
            if array_name in arrays:
                self.views[view_name] = torch.from_numpy(arrays[array_name]).float().unsqueeze(1)
        self.scalar_features = (
            torch.from_numpy(arrays["scalar_features"]).float()
            if "scalar_features" in arrays else None
        )
        self.labels = torch.from_numpy(labels).long()
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {name: value[idx] for name, value in self.views.items()}
        if self.augment:
            item = {name: value + torch.randn_like(value) * 0.005
                    for name, value in item.items()}
        item["label"] = self.labels[idx]
        if self.scalar_features is not None:
            item["scalar_features"] = self.scalar_features[idx]
        return item


def standardize_scalar_features(
    values: np.ndarray, train_idx: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, list]]:
    """Impute and standardize scalars using training-partition statistics only."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("scalar_features must be a two-dimensional array")
    train_values = values[np.asarray(train_idx)]
    medians = np.nanmedian(train_values, axis=0)
    if not np.isfinite(medians).all():
        bad = np.flatnonzero(~np.isfinite(medians)).tolist()
        raise ValueError(f"Scalar features are entirely missing in training columns: {bad}")
    imputed = np.where(np.isfinite(values), values, medians)
    train_imputed = imputed[np.asarray(train_idx)]
    means = train_imputed.mean(axis=0)
    scales = train_imputed.std(axis=0)
    scales = np.where(scales < 1e-12, 1.0, scales)
    transformed = ((imputed - means) / scales).astype(np.float32)
    if not np.isfinite(transformed).all():
        raise ValueError("Non-finite values remain after scalar preprocessing")
    return transformed, {
        "medians": medians.tolist(),
        "means": means.tolist(),
        "scales": scales.tolist(),
    }


def split_by_star(
    kepids: np.ndarray,
    labels: np.ndarray,
    val_size:  float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split indices by unique KepID (star) to prevent data leakage.
    Returns (train_idx, val_idx, test_idx).
    """
    n = len(kepids)
    all_idx = np.arange(n)

    # First split off test set
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_val_idx, test_idx = next(splitter.split(all_idx, labels, groups=kepids))

    # Then split val from train
    val_fraction = val_size / (1 - test_size)
    splitter2 = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(
        splitter2.split(train_val_idx, labels[train_val_idx],
                        groups=kepids[train_val_idx])
    )
    train_idx = train_val_idx[train_idx]
    val_idx   = train_val_idx[val_idx]

    return train_idx, val_idx, test_idx


def verify_no_kepid_overlap(
    kepids: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> None:
    """Raise if any KepID appears in more than one partition."""
    train_k = set(np.unique(kepids[train_idx]).tolist())
    val_k = set(np.unique(kepids[val_idx]).tolist())
    test_k = set(np.unique(kepids[test_idx]).tolist())
    overlaps = {
        "train∩val": train_k & val_k,
        "train∩test": train_k & test_k,
        "val∩test": val_k & test_k,
    }
    bad = {name: sorted(ids) for name, ids in overlaps.items() if ids}
    if bad:
        raise ValueError(f"KepID overlap detected between partitions: {bad}")


def partition_stats(
    name: str,
    idx: np.ndarray,
    kepids: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, int]:
    stats = {
        "events": int(len(idx)),
        "unique_stars": int(len(np.unique(kepids[idx]))),
        "planet_candidates": int((labels[idx] == 1).sum()),
        "false_positives": int((labels[idx] == 0).sum()),
    }
    print(
        f"[Dataset] {name}: total events={stats['events']}, "
        f"unique stars={stats['unique_stars']}, "
        f"planet candidates={stats['planet_candidates']}, "
        f"false positives={stats['false_positives']}"
    )
    return stats


def split_path_for_seed(processed_dir: Union[str, Path], seed: int) -> Path:
    return Path(processed_dir) / f"split_seed{seed}.npz"


def save_split(
    path: Union[str, Path],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    kepids: np.ndarray,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        train_idx=np.asarray(train_idx),
        val_idx=np.asarray(val_idx),
        test_idx=np.asarray(test_idx),
        train_kepids=np.asarray(kepids[train_idx]),
        val_kepids=np.asarray(kepids[val_idx]),
        test_kepids=np.asarray(kepids[test_idx]),
    )


def load_split(path: Union[str, Path]) -> Dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def get_or_create_split(
    processed_dir: Union[str, Path],
    kepids: np.ndarray,
    labels: np.ndarray,
    seed: int = 42,
    val_size: float = 0.15,
    test_size: float = 0.15,
) -> Dict[str, np.ndarray]:
    """
    Save and reuse the exact group-based split.

    File: data/processed/split_seed{seed}.npz
    If it already exists, load it rather than generating a new split.
    """
    processed_dir = Path(processed_dir)
    path = split_path_for_seed(processed_dir, seed)

    if path.exists():
        split = load_split(path)
        train_idx = np.asarray(split["train_idx"])
        val_idx = np.asarray(split["val_idx"])
        test_idx = np.asarray(split["test_idx"])
        combined = np.concatenate([train_idx, val_idx, test_idx])
        if len(combined) != len(kepids) or set(combined.tolist()) != set(range(len(kepids))):
            raise ValueError(f"Saved split {path} does not match the current processed dataset")
        print(f"[Dataset] Loaded saved split from {path}")
    else:
        train_idx, val_idx, test_idx = split_by_star(
            kepids, labels, val_size=val_size, test_size=test_size, seed=seed
        )
        save_split(path, train_idx, val_idx, test_idx, kepids)
        split = load_split(path)
        print(f"[Dataset] Saved split to {path}")

    verify_no_kepid_overlap(kepids, train_idx, val_idx, test_idx)

    # Keep saved KepID arrays aligned with indices.
    split["train_idx"] = train_idx
    split["val_idx"] = val_idx
    split["test_idx"] = test_idx
    split["train_kepids"] = np.asarray(kepids[train_idx])
    split["val_kepids"] = np.asarray(kepids[val_idx])
    split["test_kepids"] = np.asarray(kepids[test_idx])
    return split


def make_weighted_sampler(labels: np.ndarray) -> WeightedRandomSampler:
    """Oversample the minority class (planet candidates)."""
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts.astype(float)
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).float(),
        num_samples=len(sample_weights),
        replacement=True,
    )


def load_processed_data(processed_dir: Path) -> Dict[str, np.ndarray]:
    """Load all saved numpy arrays from the processed directory."""
    arrays = {}
    for name in ["global_views", "local_views", "secondary_views",
                  "odd_views", "even_views", "scalar_features",
                  "centroid_global_views", "centroid_local_views",
                  "labels", "kepids"]:
        fpath = processed_dir / f"{name}.npy"
        if fpath.exists():
            arrays[name] = np.load(fpath)
    return arrays


def get_dataloaders(
    processed_dir: Path,
    approach: int = 1,
    batch_size: int = 64,
    num_workers: int = 0,
    seed: int = 42,
    split_seed: Optional[int] = None,
    use_weighted_sampler: Optional[bool] = None,
    include_centroid: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train/val/test DataLoaders for a given approach (0, 1, 2, 3, or 4).

    ``include_centroid`` (approach 4 only) adds the phase-folded centroid
    views produced by ``src.data.enrich_dr25_centroids``.
    """
    processed_dir = Path(processed_dir)
    data = load_processed_data(processed_dir)
    kepids = data["kepids"]
    labels = data["labels"]

    split = get_or_create_split(
        processed_dir, kepids, labels, seed=seed if split_seed is None else split_seed
    )
    train_idx, val_idx, test_idx = split["train_idx"], split["val_idx"], split["test_idx"]
    if "scalar_features" in data:
        data["scalar_features"], _ = standardize_scalar_features(
            data["scalar_features"], train_idx
        )

    print(f"[Dataset] Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    partition_stats("train", train_idx, kepids, labels)
    partition_stats("val", val_idx, kepids, labels)
    partition_stats("test", test_idx, kepids, labels)

    def _subset(idx, augment=False):
        if approach in (0, 1, 2):
            return ExoplanetDataset(
                data["global_views"][idx],
                data["local_views"][idx],
                labels[idx],
                augment=augment,
            )
        if approach == 3:
            def optional_subset(name, width):
                return data[name][idx] if name in data else np.zeros((len(idx), width))

            return MultiDiagnosticDataset(
                data["global_views"][idx],
                data["local_views"][idx],
                optional_subset("secondary_views", 201),
                optional_subset("odd_views", 201),
                optional_subset("even_views", 201),
                optional_subset("scalar_features", 7),
                labels[idx],
                augment=augment,
            )
        if approach == 4:
            required = ["global_views", "local_views", "secondary_views", "odd_views", "even_views"]
            missing = [name for name in required if name not in data]
            if missing:
                raise ValueError(f"Controlled model requires processed arrays: {missing}")
            arrays = {name: data[name][idx] for name in required}
            if "scalar_features" in data:
                arrays["scalar_features"] = data["scalar_features"][idx]
            if include_centroid:
                missing = [name for name in CENTROID_ARRAYS.values() if name not in data]
                if missing:
                    raise ValueError(
                        f"Centroid variants require processed arrays {missing}; run "
                        "python -m src.data.enrich_dr25_centroids --confirm-preprocess"
                    )
                for name in CENTROID_ARRAYS.values():
                    arrays[name] = data[name][idx]
            return ControlledViewDataset(arrays, labels[idx], augment=augment)
        raise ValueError(f"Invalid approach: {approach}")

    train_ds = _subset(train_idx, augment=True)
    val_ds   = _subset(val_idx,   augment=False)
    test_ds  = _subset(test_idx,  augment=False)

    if use_weighted_sampler is None:
        use_weighted_sampler = approach != 4
    sampler = make_weighted_sampler(labels[train_idx]) if use_weighted_sampler else None
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        shuffle=sampler is None, num_workers=num_workers,
        pin_memory=True, drop_last=False,
    )
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)

    return train_loader, val_loader, test_loader
