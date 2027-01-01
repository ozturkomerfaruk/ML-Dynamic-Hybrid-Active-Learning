"""UCI Human Activity Recognition (HAR) dataset downloader and loader."""

from __future__ import annotations

import logging
import shutil
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.datasets.base import Dataset

logger = logging.getLogger(__name__)

DEFAULT_HAR_URLS: tuple[str, ...] = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
)

REQUIRED_HAR_FILES: tuple[str, ...] = (
    "features.txt",
    "activity_labels.txt",
    "train/X_train.txt",
    "train/y_train.txt",
    "train/subject_train.txt",
    "test/X_test.txt",
    "test/y_test.txt",
    "test/subject_test.txt",
)


def _is_complete_har_dir(candidate: Path) -> bool:
    return candidate.is_dir() and all(
        (candidate / rel_path).is_file() for rel_path in REQUIRED_HAR_FILES
    )


def _find_extracted_har_dir(root_dir: Path) -> Path | None:
    direct_candidates = [root_dir, root_dir / "UCI HAR Dataset"]
    for candidate in direct_candidates:
        if _is_complete_har_dir(candidate):
            return candidate
    if root_dir.is_dir():
        for path in sorted(root_dir.rglob("features.txt")):
            if "__MACOSX" in path.parts:
                continue
            parent = path.parent
            if _is_complete_har_dir(parent):
                return parent
    return None


def _safe_extract_zip(archive_path: Path, destination: Path) -> None:
    dest_resolved = destination.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            member_path = (destination / member.filename).resolve()
            if not member_path.is_relative_to(dest_resolved):
                raise ValueError(
                    f"Unsafe archive member outside target directory: {member.filename}"
                )
        zf.extractall(destination)


def download_har_dataset(
    raw_dir: str | Path = Path("data/raw/har"),
    urls: Sequence[str] = DEFAULT_HAR_URLS,
    timeout: int = 120,
    force_download: bool = False,
) -> Path:
    """Ensure the official UCI HAR dataset is downloaded and extracted locally."""
    target_root = Path(raw_dir)
    if not force_download:
        existing = _find_extracted_har_dir(target_root)
        if existing is not None:
            return existing

    target_root.mkdir(parents=True, exist_ok=True)
    zip_path = target_root / "UCI_HAR_Dataset.zip"

    if force_download or not zip_path.is_file():
        last_error: Exception | None = None
        for url in urls:
            try:
                logger.info("Downloading UCI HAR dataset from %s", url)
                tmp_path = target_root / "UCI_HAR_Dataset.zip.part"
                with urllib.request.urlopen(url, timeout=timeout) as response:
                    with tmp_path.open("wb") as out_handle:
                        shutil.copyfileobj(response, out_handle)
                tmp_path.replace(zip_path)
                last_error = None
                break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                logger.warning("Download attempt failed for %s: %s", url, exc)
                last_error = exc
        if last_error is not None:
            raise RuntimeError(
                f"Failed to download UCI HAR dataset from all configured URLs: {urls}"
            ) from last_error

    _safe_extract_zip(zip_path, target_root)

    # Some UCI archive mirrors wrap `UCI HAR Dataset.zip` inside an outer archive.
    extracted = _find_extracted_har_dir(target_root)
    if extracted is None:
        nested_zips = [
            p for p in sorted(target_root.rglob("*.zip")) if p.resolve() != zip_path.resolve()
        ]
        for nested in nested_zips:
            _safe_extract_zip(nested, target_root)
        extracted = _find_extracted_har_dir(target_root)

    if extracted is None:
        raise FileNotFoundError(
            f"Extracted UCI HAR files could not be located under {target_root}."
        )
    return extracted


def _load_feature_names(features_path: Path) -> tuple[str, ...]:
    raw_names: list[str] = []
    with features_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) >= 2:
                raw_names.append(parts[1])

    counts = Counter(raw_names)
    seen: Counter[str] = Counter()
    unique_names: list[str] = []
    for idx, name in enumerate(raw_names, start=1):
        if counts[name] > 1:
            seen[name] += 1
            unique_names.append(f"{name}__col{idx}")
        else:
            unique_names.append(name)
    return tuple(unique_names)


def _load_activity_labels(labels_path: Path) -> tuple[str, ...]:
    entries: list[tuple[int, str]] = []
    with labels_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) >= 2:
                entries.append((int(parts[0]), parts[1]))
    entries.sort(key=lambda item: item[0])
    return tuple(name for _, name in entries)


def _read_matrix(path: Path) -> np.ndarray:
    frame = pd.read_csv(path, sep=r"\s+", header=None, dtype=np.float64)
    return np.ascontiguousarray(frame.to_numpy(dtype=np.float64))


def _read_int_vector(path: Path) -> np.ndarray:
    return np.ascontiguousarray(np.loadtxt(path, dtype=np.int64).reshape(-1))


def load_har_dataset(
    raw_dir: str | Path = Path("data/raw/har"),
    label_offset: int = -1,
    urls: Sequence[str] = DEFAULT_HAR_URLS,
    download: bool = True,
) -> Dataset:
    """Load UCI HAR preserving the original subject-disjoint train/test split."""
    target_root = Path(raw_dir)
    dataset_dir = _find_extracted_har_dir(target_root)
    if dataset_dir is None:
        if not download:
            raise FileNotFoundError(
                f"UCI HAR dataset not found under {target_root} and download=False."
            )
        dataset_dir = download_har_dataset(raw_dir=target_root, urls=urls)

    X_train = _read_matrix(dataset_dir / "train" / "X_train.txt")
    y_train_raw = _read_int_vector(dataset_dir / "train" / "y_train.txt")
    train_subjects = _read_int_vector(dataset_dir / "train" / "subject_train.txt")

    X_test = _read_matrix(dataset_dir / "test" / "X_test.txt")
    y_test_raw = _read_int_vector(dataset_dir / "test" / "y_test.txt")
    test_subjects = _read_int_vector(dataset_dir / "test" / "subject_test.txt")

    y_train = np.ascontiguousarray(y_train_raw + label_offset, dtype=np.int64)
    y_test = np.ascontiguousarray(y_test_raw + label_offset, dtype=np.int64)

    feature_names = _load_feature_names(dataset_dir / "features.txt")
    class_names = _load_activity_labels(dataset_dir / "activity_labels.txt")

    return Dataset(
        name="har",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        num_classes=len(class_names),
        feature_names=feature_names,
        class_names=class_names,
        train_subjects=train_subjects,
        test_subjects=test_subjects,
    )
