"""Unit and integration tests for Phase 2 Dataset Management."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.datasets import Dataset, DatasetFactory, load_dataset, load_digits_dataset, load_har_dataset
from src.utils.config import DEFAULT_CONFIG_PATH, load_config


def test_dataset_dataclass_validation() -> None:
    X_tr = np.zeros((4, 3), dtype=np.float64)
    y_tr = np.array([0, 1, 0, 1], dtype=np.int64)
    X_te = np.ones((2, 3), dtype=np.float64)
    y_te = np.array([0, 1], dtype=np.int64)

    ds = Dataset(
        name="toy",
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        num_classes=2,
        train_subjects=np.array([1, 1, 2, 2]),
        test_subjects=np.array([3, 4]),
    )
    assert ds.num_features == 3
    assert ds.num_train == 4
    assert ds.num_test == 2
    assert ds.total_samples == 6

    # Reject subject overlap between train and test
    with pytest.raises(ValueError, match="Subject leakage"):
        Dataset(
            name="leaky",
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            num_classes=2,
            train_subjects=np.array([1, 1, 2, 3]),
            test_subjects=np.array([3, 4]),
        )

    # Reject out-of-range class labels
    with pytest.raises(ValueError, match="labels must lie"):
        Dataset(
            name="bad_labels",
            X_train=X_tr,
            y_train=np.array([1, 2, 1, 2], dtype=np.int64),
            X_test=X_te,
            y_test=y_te,
            num_classes=2,
        )


def test_digits_dataset_split_stratification_and_reproducibility() -> None:
    config = load_config(DEFAULT_CONFIG_PATH)
    ds1 = DatasetFactory.load("digits", config=config)
    ds2 = load_dataset("digits", config=config)

    assert ds1.name == "digits"
    assert ds1.num_classes == 10
    assert ds1.num_features == 64
    assert ds1.total_samples == 1797
    assert ds1.num_train == 1437
    assert ds1.num_test == 360
    assert ds1.X_train.dtype == np.float64
    assert ds1.y_train.dtype == np.int64
    assert set(np.unique(ds1.y_train).tolist()) == set(range(10))
    assert set(np.unique(ds1.y_test).tolist()) == set(range(10))

    # Reproducibility with fixed split_seed
    assert np.array_equal(ds1.X_train, ds2.X_train)
    assert np.array_equal(ds1.y_train, ds2.y_train)
    assert np.array_equal(ds1.X_test, ds2.X_test)
    assert np.array_equal(ds1.y_test, ds2.y_test)

    # Different seed produces a different split while keeping exact sizes
    ds_other = load_digits_dataset(split_seed=123)
    assert ds_other.num_train == ds1.num_train
    assert ds_other.num_test == ds1.num_test
    assert not np.array_equal(ds1.y_train, ds_other.y_train)

    # Stratification check: per-class proportions match closely between train and test
    train_props = np.bincount(ds1.y_train, minlength=10) / ds1.num_train
    test_props = np.bincount(ds1.y_test, minlength=10) / ds1.num_test
    assert np.allclose(train_props, test_props, atol=0.005)


def test_har_dataset_synthetic_fixture(tmp_path: Path) -> None:
    har_root = tmp_path / "UCI HAR Dataset"
    (har_root / "train").mkdir(parents=True)
    (har_root / "test").mkdir(parents=True)

    (har_root / "features.txt").write_text(
        "1 feat_a\n2 dup_feat\n3 dup_feat\n", encoding="utf-8"
    )
    (har_root / "activity_labels.txt").write_text(
        "1 WALKING\n2 WALKING_UPSTAIRS\n3 WALKING_DOWNSTAIRS\n"
        "4 SITTING\n5 STANDING\n6 LAYING\n",
        encoding="utf-8",
    )
    (har_root / "train" / "X_train.txt").write_text(
        "0.1 0.2 0.3\n0.4 0.5 0.6\n0.7 0.8 0.9\n"
        "-0.1 -0.2 -0.3\n-0.4 -0.5 -0.6\n-0.7 -0.8 -0.9\n",
        encoding="utf-8",
    )
    (har_root / "train" / "y_train.txt").write_text("1\n2\n3\n4\n5\n6\n", encoding="utf-8")
    (har_root / "train" / "subject_train.txt").write_text(
        "1\n1\n3\n3\n5\n5\n", encoding="utf-8"
    )
    (har_root / "test" / "X_test.txt").write_text(
        "0.2 0.3 0.4\n-0.2 -0.3 -0.4\n", encoding="utf-8"
    )
    (har_root / "test" / "y_test.txt").write_text("1\n6\n", encoding="utf-8")
    (har_root / "test" / "subject_test.txt").write_text("2\n4\n", encoding="utf-8")

    ds = load_har_dataset(raw_dir=tmp_path, download=False)
    assert ds.name == "har"
    assert ds.num_classes == 6
    assert ds.num_features == 3
    assert ds.y_train.tolist() == [0, 1, 2, 3, 4, 5]
    assert ds.y_test.tolist() == [0, 5]
    assert ds.feature_names == ("feat_a", "dup_feat__col2", "dup_feat__col3")
    assert ds.class_names == (
        "WALKING",
        "WALKING_UPSTAIRS",
        "WALKING_DOWNSTAIRS",
        "SITTING",
        "STANDING",
        "LAYING",
    )
    assert ds.train_subjects is not None and ds.test_subjects is not None
    assert set(ds.train_subjects.tolist()).isdisjoint(set(ds.test_subjects.tolist()))


def test_real_har_dataset_loading_and_subject_split() -> None:
    config = load_config(DEFAULT_CONFIG_PATH)
    ds = DatasetFactory.load("har", config=config)

    assert ds.name == "har"
    assert ds.num_classes == 6
    assert ds.num_features == 561
    assert ds.num_train == 7352
    assert ds.num_test == 2947
    assert ds.total_samples == 10299
    assert set(np.unique(ds.y_train).tolist()) == set(range(6))
    assert set(np.unique(ds.y_test).tolist()) == set(range(6))
    assert ds.train_subjects is not None and ds.test_subjects is not None
    assert len(np.unique(ds.train_subjects)) == 21
    assert len(np.unique(ds.test_subjects)) == 9
    assert np.intersect1d(ds.train_subjects, ds.test_subjects).size == 0
    assert ds.feature_names is not None and len(set(ds.feature_names)) == 561
    assert not np.isnan(ds.X_train).any() and not np.isnan(ds.X_test).any()


def test_dataset_factory_rejects_unknown_name() -> None:
    assert DatasetFactory.available_datasets() == ("digits", "har")
    with pytest.raises(ValueError, match="Unsupported dataset"):
        DatasetFactory.load("unknown_dataset")
