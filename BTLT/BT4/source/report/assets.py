from __future__ import annotations

from source.settings import ProjectPaths


REQUIRED_ASSET_FILES: tuple[str, ...] = (
    "hcmus-logo.png",
    "report_mnist_grid.png",
    "report_fashion_mnist_grid.png",
    "report_chestmnist_grid.png",
    "mnist_loss.png",
    "mnist_accuracy.png",
    "mnist_confusion_matrix.png",
    "mnist_top_misclassifications.png",
    "fashion_mnist_loss.png",
    "fashion_mnist_accuracy.png",
    "fashion_mnist_confusion_matrix.png",
    "fashion_mnist_top_misclassifications.png",
    "chestmnist_loss.png",
    "chestmnist_macro_f1.png",
    "chestmnist_label_f1.png",
    "chestmnist_positive_rate_comparison.png",
)

STALE_ASSET_FILES: tuple[str, ...] = (
    "chestmnist_accuracy.png",
    "mnist_macro_f1.png",
    "fashion_mnist_macro_f1.png",
)


def cleanup_stale_assets(paths: ProjectPaths) -> list[str]:
    """Remove stale asset files that should no longer exist.

    Args:
        paths: Project path configuration.

    Returns:
        A list of removed file names.

    Raises:
        None.
    """

    removed_files: list[str] = []
    for file_name in STALE_ASSET_FILES:
        file_path = paths.report_img_dir / file_name
        if file_path.exists():
            file_path.unlink()
            removed_files.append(file_name)
    return removed_files


def verify_report_assets(paths: ProjectPaths) -> tuple[list[str], list[str]]:
    """Check which expected report assets are missing or extra.

    Args:
        paths: Project path configuration.

    Returns:
        A tuple of missing files and extra files.

    Raises:
        None.
    """

    paths.report_img_dir.mkdir(parents=True, exist_ok=True)
    existing_files = {path.name for path in paths.report_img_dir.glob("*.png")}
    required_files = set(REQUIRED_ASSET_FILES)
    missing_files = sorted(required_files - existing_files)
    extra_files = sorted(existing_files - required_files)
    return missing_files, extra_files


def refresh_analysis_assets() -> None:
    """Generate advanced report assets from saved CSV files and checkpoints.

    Args:
        None.

    Returns:
        None.

    Raises:
        FileNotFoundError: If required CSV files are missing.
        ImportError: If the helper module cannot be imported.
    """

    from refresh_lenet_assets import main as refresh_assets_main

    refresh_assets_main()
