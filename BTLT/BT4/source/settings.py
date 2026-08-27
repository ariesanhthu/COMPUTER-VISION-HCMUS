from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetConfig:
    """Store hyperparameters for one dataset.

    Args:
        name: Dataset display name.
        image_size: Input image size.
        batch_size: Batch size for data loaders.
        epochs: Number of training epochs.
        learning_rate: Optimizer learning rate.
        weight_decay: AdamW weight decay.
        val_ratio: Validation split ratio for single-label datasets.
        threshold: Sigmoid threshold for multi-label prediction.

    Returns:
        None.

    Raises:
        None.
    """

    name: str
    image_size: int
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    val_ratio: float
    threshold: float = 0.5


@dataclass(frozen=True)
class ProjectPaths:
    """Store all project paths used by the pipeline.

    Args:
        project_root: Root directory of the project.
        data_dir: Directory for downloaded datasets.
        output_dir: Directory for training outputs.
        report_dir: Directory containing the LaTeX report.
        report_img_dir: Directory for report image assets.

    Returns:
        None.

    Raises:
        None.
    """

    project_root: Path
    data_dir: Path
    output_dir: Path
    report_dir: Path
    report_img_dir: Path


def build_project_paths(project_root: Path | None = None) -> ProjectPaths:
    """Build the path configuration for the project.

    Args:
        project_root: Optional project root override.

    Returns:
        A populated ProjectPaths object.

    Raises:
        None.
    """

    resolved_root = (project_root or Path.cwd()).resolve()
    report_candidates = sorted(path for path in resolved_root.glob("*_report") if path.is_dir())
    report_dir = report_candidates[0] if report_candidates else resolved_root / "report"
    return ProjectPaths(
        project_root=resolved_root,
        data_dir=resolved_root / "data",
        output_dir=resolved_root / "cnn_outputs",
        report_dir=report_dir,
        report_img_dir=report_dir / "img",
    )


def ensure_directories(paths: ProjectPaths) -> None:
    """Create all directories required by the pipeline.

    Args:
        paths: Project path configuration.

    Returns:
        None.

    Raises:
        None.
    """

    for directory in (paths.data_dir, paths.output_dir, paths.report_img_dir):
        directory.mkdir(parents=True, exist_ok=True)


def get_default_dataset_configs() -> dict[str, DatasetConfig]:
    """Return the default dataset configurations.

    Args:
        None.

    Returns:
        A mapping from dataset name to DatasetConfig.

    Raises:
        None.
    """

    return {
        "MNIST": DatasetConfig(
            name="MNIST",
            image_size=28,
            batch_size=256,
            epochs=15,
            learning_rate=1e-3,
            weight_decay=1e-4,
            val_ratio=0.0,
            threshold=0.5,
        ),
        "Fashion-MNIST": DatasetConfig(
            name="Fashion-MNIST",
            image_size=28,
            batch_size=128,
            epochs=30,
            learning_rate=5e-4,
            weight_decay=5e-4,
            val_ratio=0.0,
            threshold=0.5,
        ),
        "ChestMNIST": DatasetConfig(
            name="ChestMNIST",
            image_size=28,
            batch_size=64,
            epochs=50,
            learning_rate=3e-4,
            weight_decay=1e-3,
            val_ratio=0.0,
            threshold=0.35,
        ),
    }


def select_dataset_configs(dataset_names: list[str] | None = None) -> dict[str, DatasetConfig]:
    """Select a subset of dataset configurations.

    Args:
        dataset_names: Optional list of dataset names to keep.

    Returns:
        A filtered mapping from dataset name to DatasetConfig.

    Raises:
        KeyError: If a requested dataset name is unknown.
    """

    configs = get_default_dataset_configs()
    if not dataset_names:
        return configs

    selected: dict[str, DatasetConfig] = {}
    for dataset_name in dataset_names:
        if dataset_name not in configs:
            raise KeyError(f"Unknown dataset: {dataset_name}")
        selected[dataset_name] = configs[dataset_name]
    return selected
