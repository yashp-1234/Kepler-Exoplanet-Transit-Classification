# ============================================================
# dataset.py
# PyTorch Dataset classes for all three model approaches.
# ============================================================

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from typing import Optional, Tuple, Dict


class ExoplanetDataset(Dataset):
    """
    Base Dataset for Approach 1 & 2: dual-view (global + local).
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
        """Light augmentation: additive Gaussian noise + small random shift."""
        noise = torch.randn_like(x) * 0.01
        x = x + noise
        # Random cyclic shift (up to 5% of length for global, ±2 bins for local)
        max_shift = max(1, int(x.shape[-1] * 0.05))
        shift = torch.randint(-max_shift, max_shift + 1, (1,)).item()
        x = torch.roll(x, shifts=shift, dims=-1)
        return x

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
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train/val/test DataLoaders for a given approach (1, 2, or 3).
    """
    data = load_processed_data(processed_dir)
    kepids = data["kepids"]
    labels = data["labels"]

    train_idx, val_idx, test_idx = split_by_star(kepids, labels, seed=seed)

    print(f"[Dataset] Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    print(f"[Dataset] Train PC: {labels[train_idx].sum()}, FP: {(labels[train_idx]==0).sum()}")

    def _subset(idx, augment=False):
        if approach in (1, 2):
            return ExoplanetDataset(
                data["global_views"][idx],
                data["local_views"][idx],
                labels[idx],
                augment=augment,
            )
        else:  # approach 3
            return MultiDiagnosticDataset(
                data["global_views"][idx],
                data["local_views"][idx],
                data.get("secondary_views", np.zeros((len(idx), 201)))[idx],
                data.get("odd_views",       np.zeros((len(idx), 201)))[idx],
                data.get("even_views",      np.zeros((len(idx), 201)))[idx],
                data.get("scalar_features", np.zeros((len(idx), 7)))[idx],
                labels[idx],
                augment=augment,
            )

    train_ds = _subset(train_idx, augment=True)
    val_ds   = _subset(val_idx,   augment=False)
    test_ds  = _subset(test_idx,  augment=False)

    sampler = make_weighted_sampler(labels[train_idx])

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              sampler=sampler, num_workers=num_workers,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)

    return train_loader, val_loader, test_loader
