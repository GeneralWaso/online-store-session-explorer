"""
Deterministic dataset ingestion, SHA-256 provenance, deduplication, and
leakage-free stratified Train / Validation / Held-Out Test splitting.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.ml.features import TARGET_COLUMN

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV_PATH = PROJECT_ROOT / "online_shoppers_intention.csv"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "backend" / "artifacts"
RANDOM_STATE = 42


@dataclass(frozen=True)
class DatasetSplits:
    """Immutable container for canonical stratified dataset partitions."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    metadata: dict[str, Any]


def compute_sha256(file_path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file."""
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def load_clean_dataset(csv_path: Path = DEFAULT_CSV_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load raw CSV, compute SHA-256, drop exact duplicate sessions prior to
    splitting (preventing train/test overlap), and attach deterministic session IDs.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found at {csv_path}")

    dataset_sha256 = compute_sha256(csv_path)
    raw_df = pd.read_csv(csv_path)
    raw_row_count = int(len(raw_df))

    clean_df = raw_df.drop_duplicates().reset_index(drop=True)
    clean_row_count = int(len(clean_df))
    duplicates_removed = raw_row_count - clean_row_count

    clean_df["session_id"] = [f"sess_{i:05d}" for i in range(clean_row_count)]
    metadata = {
        "dataset_sha256": dataset_sha256,
        "raw_row_count": raw_row_count,
        "duplicates_removed": duplicates_removed,
        "clean_row_count": clean_row_count,
    }
    return clean_df, metadata


def load_and_split_dataset(
    csv_path: Path = DEFAULT_CSV_PATH,
    random_state: int = RANDOM_STATE,
) -> DatasetSplits:
    """
    Perform canonical stratified 64% Train / 16% Val / 20% Held-Out Test split
    (80% development split into 80/20 Train/Val, leaving 20% Test untouched).
    """
    clean_df, meta = load_clean_dataset(csv_path)
    y_all = clean_df[TARGET_COLUMN].astype(int).to_numpy()
    idx_all = np.arange(len(clean_df))

    idx_dev, idx_test = train_test_split(
        idx_all, test_size=0.20, stratify=y_all, random_state=random_state
    )
    idx_train, idx_val = train_test_split(
        idx_dev, test_size=0.20, stratify=y_all[idx_dev], random_state=random_state
    )

    train_df = clean_df.iloc[idx_train].reset_index(drop=True)
    val_df = clean_df.iloc[idx_val].reset_index(drop=True)
    test_df = clean_df.iloc[idx_test].reset_index(drop=True)

    meta["random_state"] = int(random_state)
    meta["split_sizes"] = {
        "train": int(len(train_df)),
        "val": int(len(val_df)),
        "test": int(len(test_df)),
    }

    return DatasetSplits(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_train=train_df[TARGET_COLUMN].astype(int).to_numpy(),
        y_val=val_df[TARGET_COLUMN].astype(int).to_numpy(),
        y_test=test_df[TARGET_COLUMN].astype(int).to_numpy(),
        metadata=meta,
    )
