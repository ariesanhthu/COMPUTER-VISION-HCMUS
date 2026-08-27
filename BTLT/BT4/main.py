from __future__ import annotations

import argparse

import pandas as pd

from source.data.samples import export_sample_grids
from source.report.assets import cleanup_stale_assets, refresh_analysis_assets, verify_report_assets
from source.settings import build_project_paths, ensure_directories, select_dataset_configs
from source.training.engine import run_all_datasets
from source.utils import get_device, set_seed


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the training pipeline.

    Args:
        None.

    Returns:
        Parsed command-line arguments.

    Raises:
        None.
    """

    parser = argparse.ArgumentParser(description="Run the LeNet-5 training pipeline.")
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Optional dataset names to run. Default: run all configured datasets.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for reproducibility.",
    )
    parser.add_argument(
        "--skip-samples",
        action="store_true",
        help="Skip exporting sample grids.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip model training.",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Skip advanced report assets such as confusion matrices.",
    )
    return parser.parse_args()


def print_runtime_summary(dataset_configs: dict[str, object], device: object, paths: object) -> None:
    """Print a short summary of the current runtime configuration.

    Args:
        dataset_configs: Selected dataset configurations.
        device: Selected computation device.
        paths: Project path configuration.

    Returns:
        None.

    Raises:
        None.
    """

    config_table = pd.DataFrame([vars(config) for config in dataset_configs.values()])
    print(f"Device: {device}")
    print(f"Project root: {paths.project_root}")
    print(f"Output directory: {paths.output_dir}")
    print(f"Asset directory: {paths.report_img_dir}")
    print("\nSelected datasets:")
    print(config_table)


def main() -> None:
    """Run the end-to-end pipeline used to generate report artifacts.

    Args:
        None.

    Returns:
        None.

    Raises:
        KeyError: If an unknown dataset name is requested.
    """

    args = parse_args()
    paths = build_project_paths()
    ensure_directories(paths)

    set_seed(args.seed)
    device = get_device()
    dataset_configs = select_dataset_configs(args.datasets)

    print_runtime_summary(dataset_configs, device, paths)

    if not args.skip_samples:
        exported_paths = export_sample_grids(paths, dataset_configs)
        print("\nExported sample grids:")
        for exported_path in exported_paths:
            print(exported_path)

    history_df = None
    summary_df = None
    if not args.skip_train:
        history_df, summary_df = run_all_datasets(dataset_configs, paths, device)
        print("\nTraining summary:")
        print(summary_df)

    if not args.skip_analysis:
        refresh_analysis_assets()

    removed_assets = cleanup_stale_assets(paths)
    missing_assets, extra_assets = verify_report_assets(paths)
    print("\nReport asset check:")
    print("Removed stale:", removed_assets if removed_assets else "(none)")
    print("Missing:", missing_assets if missing_assets else "(none)")
    print("Extra:", extra_assets if extra_assets else "(none)")

    if history_df is not None:
        print("\nHistory rows:", len(history_df))


if __name__ == "__main__":
    main()
