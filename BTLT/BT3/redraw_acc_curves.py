"""Redraw FFNN curves with accuracy only.

Args:
Returns:
Raises:
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_acc_only(history_csv: Path, output_png: Path, title: str) -> None:
    """Plot train/test accuracy only from history CSV.

    Args:
        history_csv: Path to history CSV with epoch and accuracy columns.
        output_png: Destination PNG path.
        title: Figure title.
    Returns:
        None
    Raises:
        FileNotFoundError: If the CSV file does not exist.
        KeyError: If required columns are missing.
    """

    df = pd.read_csv(history_csv)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df["epoch"], df["train_accuracy"], marker="o", label="Train acc")
    ax.plot(df["epoch"], df["test_accuracy"], marker="o", label="Test acc")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_png, bbox_inches="tight", dpi=250)
    plt.close(fig)


def main() -> None:
    """Redraw all default dataset curves in output directory.

    Args:
        None
    Returns:
        None
    Raises:
        None
    """

    base_dir = Path(__file__).resolve().parent
    csv_dir = base_dir / "ffnn_hog_outputs" / "csv"
    img_dir = base_dir / "ffnn_hog_outputs" / "img"
    img_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("mnist_default_history.csv", "mnist_default_curves.png", "mnist_default - Accuracy"),
        ("fashion_default_history.csv", "fashion_default_curves.png", "fashion_default - Accuracy"),
        ("chest_default_history.csv", "chest_default_curves.png", "chest_default - Accuracy"),
    ]

    for csv_name, png_name, title in targets:
        plot_acc_only(
            history_csv=csv_dir / csv_name,
            output_png=img_dir / png_name,
            title=title,
        )

    print(f"Redrawn curves in: {img_dir}")


if __name__ == "__main__":
    main()
