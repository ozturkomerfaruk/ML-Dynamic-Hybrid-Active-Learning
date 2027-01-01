"""Unified dataset factory returning Datasets in the shared format."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.datasets.base import Dataset
from src.datasets.digits import load_digits_dataset
from src.datasets.har import DEFAULT_HAR_URLS, load_har_dataset


class DatasetFactory:
    """Factory for loading registered benchmark datasets through a single interface."""

    SUPPORTED_DATASETS: tuple[str, ...] = ("digits", "har")

    @classmethod
    def available_datasets(cls) -> tuple[str, ...]:
        """Return names of all supported datasets."""
        return cls.SUPPORTED_DATASETS

    @classmethod
    def load(
        cls,
        name: str,
        config: Mapping[str, Any] | None = None,
        root: str | Path | None = None,
        **kwargs: Any,
    ) -> Dataset:
        """Load ``digits`` or ``har`` using optional YAML config defaults and overrides."""
        normalized = name.strip().lower()
        datasets_cfg = config.get("datasets", {}) if config is not None else {}
        paths_cfg = config.get("paths", {}) if config is not None else {}

        if normalized == "digits":
            digits_cfg = dict(datasets_cfg.get("digits", {}))
            test_size = float(kwargs.get("test_size", digits_cfg.get("test_size", 0.2)))
            split_seed = int(kwargs.get("split_seed", digits_cfg.get("split_seed", 42)))
            stratify = bool(kwargs.get("stratify", digits_cfg.get("stratify", True)))
            return load_digits_dataset(
                test_size=test_size,
                split_seed=split_seed,
                stratify=stratify,
            )

        if normalized == "har":
            har_cfg = dict(datasets_cfg.get("har", {}))
            if "raw_dir" in kwargs:
                raw_dir = Path(kwargs["raw_dir"])
            else:
                base_raw = Path(paths_cfg.get("data_raw", "data/raw"))
                if not base_raw.is_absolute() and root is not None:
                    base_raw = Path(root) / base_raw
                raw_subdir = str(har_cfg.get("raw_subdir", "har"))
                raw_dir = base_raw / raw_subdir

            label_offset = int(kwargs.get("label_offset", har_cfg.get("label_offset", -1)))
            urls = tuple(kwargs.get("urls", har_cfg.get("urls", DEFAULT_HAR_URLS)))
            download = bool(kwargs.get("download", True))
            return load_har_dataset(
                raw_dir=raw_dir,
                label_offset=label_offset,
                urls=urls,
                download=download,
            )

        raise ValueError(
            f"Unsupported dataset {name!r}. Supported datasets: {cls.SUPPORTED_DATASETS}."
        )


def load_dataset(
    name: str,
    config: Mapping[str, Any] | None = None,
    root: str | Path | None = None,
    **kwargs: Any,
) -> Dataset:
    """Convenience wrapper around ``DatasetFactory.load``."""
    return DatasetFactory.load(name=name, config=config, root=root, **kwargs)
