"""Generate sample and result figures for the report.

Args:
Returns:
Raises:
"""

from __future__ import annotations

from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from torchvision import datasets
from torchvision.transforms import ToTensor

from medmnist import INFO
import medmnist


def set_seed(seed: int) -> None:
    """Set random seed for reproducible sample selection.

    Args:
        seed: Seed value.
    Returns:
        None
    Raises:
        None
    """

    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs(base_dir: Path) -> tuple[Path, Path]:
    """Return output and data directories, ensuring they exist.

    Args:
        base_dir: Project root directory.
    Returns:
        Tuple of image directory and data directory.
    Raises:
        None
    """

    img_dir = base_dir / "23127266_report" / "img"
    data_dir = base_dir / "data"
    img_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    return img_dir, data_dir


def _draw_grid(
    images: list[np.ndarray],
    labels: list[str],
    title: str,
    out_path: Path,
    nrows: int = 2,
    ncols: int = 4,
) -> None:
    """Draw and save an image grid.

    Args:
        images: List of image arrays.
        labels: Display labels for each image.
        title: Figure title.
        out_path: Output figure path.
        nrows: Number of rows.
        ncols: Number of columns.
    Returns:
        None
    Raises:
        None
    """

    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 5))
    axes = axes.ravel()
    for idx, ax in enumerate(axes):
        img = images[idx]
        if img.ndim == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(img.squeeze(), cmap="gray")
        ax.set_title(labels[idx], fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close(fig)


def export_mnist_samples(data_dir: Path, out_path: Path) -> None:
    """Export sample image grid for MNIST.

    Args:
        data_dir: Dataset root directory.
        out_path: Output image path.
    Returns:
        None
    Raises:
        None
    """

    ds = datasets.MNIST(root=data_dir, train=True, download=True, transform=ToTensor())
    indices = np.random.choice(len(ds), size=8, replace=False)
    images, labels = [], []
    for idx in indices:
        x, y = ds[idx]
        images.append(x.squeeze(0).numpy())
        labels.append(str(y))
    _draw_grid(images, labels, "MNIST Samples", out_path)


def export_fashion_samples(data_dir: Path, out_path: Path) -> None:
    """Export sample image grid for Fashion-MNIST.

    Args:
        data_dir: Dataset root directory.
        out_path: Output image path.
    Returns:
        None
    Raises:
        None
    """

    ds = datasets.FashionMNIST(root=data_dir, train=True, download=True, transform=ToTensor())
    class_names = ds.classes
    indices = np.random.choice(len(ds), size=8, replace=False)
    images, labels = [], []
    for idx in indices:
        x, y = ds[idx]
        images.append(x.squeeze(0).numpy())
        labels.append(class_names[y])
    _draw_grid(images, labels, "Fashion-MNIST Samples", out_path)


def export_chest_samples(data_dir: Path, out_path: Path) -> None:
    """Export sample image grid for ChestMNIST.

    Args:
        data_dir: Dataset root directory.
        out_path: Output image path.
    Returns:
        None
    Raises:
        KeyError: If chestmnist metadata is unavailable.
    """

    info = INFO["chestmnist"]
    data_class = getattr(medmnist, info["python_class"])
    ds = data_class(split="train", transform=ToTensor(), download=True, root=data_dir)
    indices = np.random.choice(len(ds), size=8, replace=False)
    images, labels = [], []
    for idx in indices:
        x, y = ds[idx]
        images.append(x.squeeze(0).numpy())
        labels.append(str(int(np.sum(y))))
    _draw_grid(images, labels, "ChestMNIST Samples (label count)", out_path)


def plot_dataset_history(history_csv: Path, dataset_name: str, out_path: Path) -> None:
    """Plot loss and metric curves from one history CSV.

    Args:
        history_csv: CSV path containing per-epoch metrics.
        dataset_name: Dataset display name.
        out_path: Output image path.
    Returns:
        None
    Raises:
        FileNotFoundError: If history CSV does not exist.
    """

    df = pd.read_csv(history_csv)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(df["epoch"], df["train_loss"], marker="o", label="train_loss")
    axes[0].plot(df["epoch"], df["test_loss"], marker="o", label="test_loss")
    axes[0].set_title(f"{dataset_name} Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(df["epoch"], df["train_accuracy"], marker="o", label="train_acc")
    axes[1].plot(df["epoch"], df["test_accuracy"], marker="o", label="test_acc")
    axes[1].set_title(f"{dataset_name} Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_summary_results(summary_csv: Path, out_path: Path) -> None:
    """Plot summary comparison across datasets using test metrics.

    Args:
        summary_csv: Path to all_default_summary.csv.
        out_path: Output image path.
    Returns:
        None
    Raises:
        FileNotFoundError: If summary CSV does not exist.
    """

    df = pd.read_csv(summary_csv)
    test_df = df[df["Split"] == "Test"].copy()
    test_df = test_df[["Dataset", "Accuracy", "F1-score"]]

    x = np.arange(len(test_df))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width / 2, test_df["Accuracy"], width=width, label="Accuracy")
    ax.bar(x + width / 2, test_df["F1-score"], width=width, label="F1-score")
    ax.set_xticks(x)
    ax.set_xticklabels(test_df["Dataset"])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("FFNN-HOG Test Metrics Across Datasets")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close(fig)


def main() -> None:
    """Generate all required report figures.

    Args:
        None
    Returns:
        None
    Raises:
        None
    """

    set_seed(42)

    base_dir = Path(__file__).resolve().parents[2]
    img_dir, data_dir = ensure_dirs(base_dir)

    export_mnist_samples(data_dir, img_dir / "mnist_samples.png")
    export_fashion_samples(data_dir, img_dir / "fashion_mnist_samples.png")
    export_chest_samples(data_dir, img_dir / "chestmnist_samples.png")

    csv_dir = base_dir / "ffnn_hog_outputs" / "csv"
    plot_dataset_history(csv_dir / "mnist_default_history.csv", "MNIST", img_dir / "mnist_default_curves.png")
    plot_dataset_history(csv_dir / "fashion_default_history.csv", "Fashion-MNIST", img_dir / "fashion_default_curves.png")
    plot_dataset_history(csv_dir / "chest_default_history.csv", "ChestMNIST", img_dir / "chest_default_curves.png")
    plot_summary_results(csv_dir / "all_default_summary.csv", img_dir / "ffnn_default_results_3datasets.png")

    print("Generated figures in:", img_dir)


if __name__ == "__main__":
    main()
