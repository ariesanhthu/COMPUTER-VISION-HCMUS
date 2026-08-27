from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from source.settings import ProjectPaths
from source.utils import dataset_slug


def plot_training_curves(history_df: pd.DataFrame, paths: ProjectPaths) -> None:
    """Plot loss and the valid metric for each dataset.

    Args:
        history_df: Concatenated history dataframe.
        paths: Project path configuration.

    Returns:
        None.

    Raises:
        None.
    """

    paths.report_img_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    stale_paths = [
        paths.output_dir / "mnist_macro_f1.png",
        paths.output_dir / "fashion_mnist_macro_f1.png",
        paths.report_img_dir / "mnist_macro_f1.png",
        paths.report_img_dir / "fashion_mnist_macro_f1.png",
    ]
    remove_files(stale_paths)

    for dataset_name in sorted(history_df["dataset"].unique()):
        subset = history_df[history_df["dataset"] == dataset_name].sort_values("epoch").copy()
        slug = dataset_slug(dataset_name)
        metric_label = select_metric_label(subset)

        loss_long = subset.melt(
            id_vars=["epoch"],
            value_vars=["train_loss", "test_loss"],
            var_name="split",
            value_name="loss",
        )
        loss_long["split"] = loss_long["split"].str.replace("_loss", "", regex=False)

        loss_path = paths.output_dir / f"{slug}_loss.png"
        save_line_plot(
            dataframe=loss_long,
            x="epoch",
            y="loss",
            hue="split",
            title=f"{dataset_name} - Loss",
            xlabel="Epoch",
            output_path=loss_path,
        )
        shutil.copy2(loss_path, paths.report_img_dir / loss_path.name)

        if metric_label is None:
            print(f"[plot] Skip metric plot for {dataset_name}: no valid metric columns found.")
            continue

        train_metric_col = f"train_{metric_label}"
        test_metric_col = f"test_{metric_label}"
        metric_long = subset.melt(
            id_vars=["epoch"],
            value_vars=[train_metric_col, test_metric_col],
            var_name="split_col",
            value_name="metric",
        ).dropna(subset=["metric"])
        metric_long["split"] = metric_long["split_col"].map(lambda value: value.split("_", 1)[0])

        metric_path = paths.output_dir / f"{slug}_{metric_label}.png"
        save_line_plot(
            dataframe=metric_long,
            x="epoch",
            y="metric",
            hue="split",
            title=f"{dataset_name} - {metric_label}",
            xlabel="Epoch",
            output_path=metric_path,
        )
        shutil.copy2(metric_path, paths.report_img_dir / metric_path.name)
        print(f"[plot] Saved {loss_path.name} and {metric_path.name}")


def select_metric_label(history_df: pd.DataFrame) -> str | None:
    """Select the first metric column that contains real values.

    Args:
        history_df: History dataframe for one dataset.

    Returns:
        The metric label or None if nothing is available.

    Raises:
        None.
    """

    for suffix in ("accuracy", "macro_f1", "exact_match"):
        train_col = f"train_{suffix}"
        test_col = f"test_{suffix}"
        if train_col in history_df.columns and test_col in history_df.columns:
            if history_df[[train_col, test_col]].notna().any().any():
                return suffix
    return None


def save_line_plot(
    dataframe: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    title: str,
    xlabel: str,
    output_path: Path,
) -> None:
    """Save a line plot to disk.

    Args:
        dataframe: Input dataframe.
        x: X-axis column.
        y: Y-axis column.
        hue: Hue column.
        title: Plot title.
        xlabel: X-axis label.
        output_path: Output PNG path.

    Returns:
        None.

    Raises:
        None.
    """

    figure, axis = plt.subplots(figsize=(9, 4.5))
    sns.lineplot(data=dataframe, x=x, y=y, hue=hue, ax=axis, marker="o", markersize=3)
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def sync_output_pngs(paths: ProjectPaths, output_dir: Path | None = None) -> None:
    """Copy exported PNG files into the report asset directory.

    Args:
        paths: Project path configuration.
        output_dir: Optional source directory override.

    Returns:
        None.

    Raises:
        None.
    """

    source_dir = output_dir or paths.output_dir
    paths.report_img_dir.mkdir(parents=True, exist_ok=True)

    stale_paths = [
        paths.report_img_dir / "mnist_macro_f1.png",
        paths.report_img_dir / "fashion_mnist_macro_f1.png",
    ]
    remove_files(stale_paths)

    png_paths = sorted(source_dir.glob("*.png"))
    for path in png_paths:
        shutil.copy2(path, paths.report_img_dir / path.name)
    print(f"[sync] {len(png_paths)} PNG files: {source_dir} -> {paths.report_img_dir}")


def remove_files(paths: list[Path]) -> None:
    """Delete files if they already exist.

    Args:
        paths: File paths to remove.

    Returns:
        None.

    Raises:
        None.
    """

    for path in paths:
        if path.exists():
            path.unlink()
