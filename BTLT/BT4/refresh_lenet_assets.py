from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import datasets, transforms

try:
    import medmnist
    from medmnist import INFO
except ImportError:  # pragma: no cover
    medmnist = None
    INFO = None


PROJECT_ROOT = Path(__file__).resolve().parent
REPORT_DIR_CANDIDATES = sorted(path for path in PROJECT_ROOT.glob("*_report") if path.is_dir())
REPORT_DIR = REPORT_DIR_CANDIDATES[0] if REPORT_DIR_CANDIDATES else PROJECT_ROOT / "report"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "cnn_outputs"
REPORT_IMG_DIR = REPORT_DIR / "img"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ChestMNISTDatasetWrapper(Dataset):
    """Wrap ChestMNIST samples for BCE-compatible labels.

    Args:
        base_dataset: Underlying MedMNIST dataset instance.

    Returns:
        None.

    Raises:
        None.
    """

    def __init__(self, base_dataset: Dataset) -> None:
        """Initialize the wrapper.

        Args:
            base_dataset: Underlying MedMNIST dataset instance.

        Returns:
            None.

        Raises:
            None.
        """
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        """Return dataset length.

        Args:
            None.

        Returns:
            Number of samples.

        Raises:
            None.
        """
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one sample with float labels.

        Args:
            index: Sample index.

        Returns:
            A tuple of image tensor and label tensor.

        Raises:
            None.
        """
        image, label = self.base_dataset[index]
        label_tensor = torch.as_tensor(label, dtype=torch.float32).view(-1)
        return image, label_tensor


class LeNet5(nn.Module):
    """Define the LeNet-5 model used in the notebook.

    Args:
        num_classes: Output dimension of the classifier head.

    Returns:
        None.

    Raises:
        None.
    """

    def __init__(self, num_classes: int) -> None:
        """Initialize the network layers.

        Args:
            num_classes: Output dimension of the classifier head.

        Returns:
            None.

        Raises:
            None.
        """
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.Tanh(),
            nn.Linear(120, 84),
            nn.Tanh(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass.

        Args:
            x: Input batch tensor.

        Returns:
            Model logits.

        Raises:
            None.
        """
        return self.classifier(self.features(x))


def dataset_slug(dataset_name: str) -> str:
    """Convert a dataset name into the PNG/checkpoint slug.

    Args:
        dataset_name: Human-readable dataset name.

    Returns:
        Filesystem-safe slug.

    Raises:
        None.
    """
    return dataset_name.lower().replace("-", "_")


def pick_metric_label(subset: pd.DataFrame) -> str | None:
    """Pick the metric column that contains real values.

    Args:
        subset: History rows for one dataset.

    Returns:
        The metric suffix or None if no metric columns contain values.

    Raises:
        None.
    """
    for suffix in ("accuracy", "macro_f1", "exact_match"):
        train_col = f"train_{suffix}"
        test_col = f"test_{suffix}"
        if train_col in subset.columns and test_col in subset.columns:
            if subset[[train_col, test_col]].notna().any().any():
                return suffix
    return None


def plot_training_curves(history_df: pd.DataFrame) -> None:
    """Draw loss and metric curves from the history CSV.

    Args:
        history_df: Full training history dataframe.

    Returns:
        None.

    Raises:
        None.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    stale_wrong_metric_paths = [
        OUTPUT_DIR / "mnist_macro_f1.png",
        OUTPUT_DIR / "fashion_mnist_macro_f1.png",
        REPORT_IMG_DIR / "mnist_macro_f1.png",
        REPORT_IMG_DIR / "fashion_mnist_macro_f1.png",
    ]
    for stale_path in stale_wrong_metric_paths:
        if stale_path.exists():
            stale_path.unlink()

    for dataset_name in sorted(history_df["dataset"].unique()):
        subset = history_df[history_df["dataset"] == dataset_name].sort_values("epoch").copy()
        slug = dataset_slug(dataset_name)

        loss_long = subset.melt(
            id_vars=["epoch"],
            value_vars=["train_loss", "test_loss"],
            var_name="split",
            value_name="loss",
        )
        loss_long["split"] = loss_long["split"].str.replace("_loss", "", regex=False)

        fig, ax = plt.subplots(figsize=(9, 4.5))
        sns.lineplot(data=loss_long, x="epoch", y="loss", hue="split", ax=ax, marker="o", markersize=3)
        ax.set_title(f"{dataset_name} - Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        fig.tight_layout()
        loss_path = OUTPUT_DIR / f"{slug}_loss.png"
        fig.savefig(loss_path, dpi=150)
        shutil.copy2(loss_path, REPORT_IMG_DIR / loss_path.name)
        plt.close(fig)

        metric_label = pick_metric_label(subset)
        if metric_label is None:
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

        fig, ax = plt.subplots(figsize=(9, 4.5))
        sns.lineplot(data=metric_long, x="epoch", y="metric", hue="split", ax=ax, marker="o", markersize=3)
        ax.set_title(f"{dataset_name} - {metric_label}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric_label)
        fig.tight_layout()
        metric_path = OUTPUT_DIR / f"{slug}_{metric_label}.png"
        fig.savefig(metric_path, dpi=150)
        shutil.copy2(metric_path, REPORT_IMG_DIR / metric_path.name)
        plt.close(fig)
        print(f"[plot] saved {loss_path.name} and {metric_path.name}")


def build_test_loader(dataset_name: str, image_size: int, batch_size: int) -> tuple[DataLoader, list[str] | None, str]:
    """Build the test loader required for error analysis.

    Args:
        dataset_name: Dataset identifier.
        image_size: Input image size.
        batch_size: Batch size for evaluation.

    Returns:
        A tuple of test loader, class names, and task type.

    Raises:
        RuntimeError: If the requested dataset is unsupported.
    """
    if dataset_name == "MNIST":
        transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5,), std=(0.5,)),
            ]
        )
        dataset = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transform)
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0), [str(i) for i in range(10)], "single_label"

    if dataset_name == "Fashion-MNIST":
        transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5,), std=(0.5,)),
            ]
        )
        dataset = datasets.FashionMNIST(root=DATA_DIR, train=False, download=True, transform=transform)
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0), list(dataset.classes), "single_label"

    if dataset_name == "ChestMNIST":
        if medmnist is None or INFO is None:
            raise RuntimeError("medmnist is required for ChestMNIST analysis.")
        info = INFO["chestmnist"]
        data_class = getattr(medmnist, info["python_class"])
        transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5,), std=(0.25,)),
            ]
        )
        dataset = ChestMNISTDatasetWrapper(
            data_class(split="test", transform=transform, download=True, root=DATA_DIR)
        )
        class_names = [str(label) for label in info["label"].values()]
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0), class_names, "multi_label"

    raise RuntimeError(f"Unsupported dataset: {dataset_name}")


def plot_single_label_error_analysis(
    dataset_name: str,
    class_names: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    """Plot confusion matrix and dominant confusions for a single-label task.

    Args:
        dataset_name: Dataset identifier.
        class_names: Display names for classes.
        y_true: Ground-truth class indices.
        y_pred: Predicted class indices.

    Returns:
        None.

    Raises:
        None.
    """
    slug = dataset_slug(dataset_name)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, cmap="Blues", annot=len(class_names) <= 10, fmt="d", ax=ax)
    ax.set_title(f"{dataset_name} - Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names, rotation=0)
    fig.tight_layout()
    cm_path = OUTPUT_DIR / f"{slug}_confusion_matrix.png"
    fig.savefig(cm_path, dpi=160)
    shutil.copy2(cm_path, REPORT_IMG_DIR / cm_path.name)
    plt.close(fig)

    confusion_rows: list[dict[str, int | str]] = []
    for true_idx in range(cm.shape[0]):
        for pred_idx in range(cm.shape[1]):
            if true_idx == pred_idx or cm[true_idx, pred_idx] == 0:
                continue
            confusion_rows.append(
                {
                    "pair": f"{class_names[true_idx]} -> {class_names[pred_idx]}",
                    "count": int(cm[true_idx, pred_idx]),
                }
            )

    if not confusion_rows:
        return

    top_confusions = pd.DataFrame(confusion_rows).sort_values("count", ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.barplot(
        data=top_confusions,
        x="count",
        y="pair",
        hue="pair",
        dodge=False,
        legend=False,
        palette="mako",
        ax=ax,
    )
    ax.set_title(f"{dataset_name} - Top Misclassifications")
    ax.set_xlabel("Number of test samples")
    ax.set_ylabel("Confusion pair")
    fig.tight_layout()
    dist_path = OUTPUT_DIR / f"{slug}_top_misclassifications.png"
    fig.savefig(dist_path, dpi=160)
    shutil.copy2(dist_path, REPORT_IMG_DIR / dist_path.name)
    plt.close(fig)


def plot_chestmnist_error_analysis(
    class_names: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    """Plot per-label error summaries for ChestMNIST.

    Args:
        class_names: ChestMNIST label names.
        y_true: Ground-truth binary matrix.
        y_pred: Predicted binary matrix.

    Returns:
        None.

    Raises:
        None.
    """
    label_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    label_df = pd.DataFrame({"label": class_names, "f1": label_f1}).sort_values("f1")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(
        data=label_df,
        x="f1",
        y="label",
        hue="label",
        dodge=False,
        legend=False,
        palette="viridis",
        ax=ax,
    )
    ax.set_title("ChestMNIST - Per-label F1")
    ax.set_xlabel("F1 score")
    ax.set_ylabel("Label")
    fig.tight_layout()
    f1_path = OUTPUT_DIR / "chestmnist_label_f1.png"
    fig.savefig(f1_path, dpi=160)
    shutil.copy2(f1_path, REPORT_IMG_DIR / f1_path.name)
    plt.close(fig)

    rate_df = pd.DataFrame(
        {
            "label": class_names,
            "ground_truth_positive_rate": y_true.mean(axis=0),
            "predicted_positive_rate": y_pred.mean(axis=0),
        }
    ).melt(id_vars=["label"], var_name="rate_type", value_name="rate")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=rate_df, x="rate", y="label", hue="rate_type", ax=ax)
    ax.set_title("ChestMNIST - Positive Rate Comparison")
    ax.set_xlabel("Rate")
    ax.set_ylabel("Label")
    fig.tight_layout()
    rate_path = OUTPUT_DIR / "chestmnist_positive_rate_comparison.png"
    fig.savefig(rate_path, dpi=160)
    shutil.copy2(rate_path, REPORT_IMG_DIR / rate_path.name)
    plt.close(fig)


def refresh_prediction_analysis(summary_df: pd.DataFrame) -> None:
    """Generate prediction-analysis plots if checkpoints are available.

    Args:
        summary_df: Summary dataframe containing checkpoint paths.

    Returns:
        None.

    Raises:
        None.
    """
    for row in summary_df.itertuples(index=False):
        checkpoint_path = Path(row.checkpoint)
        if not checkpoint_path.exists():
            print(f"[skip] missing checkpoint: {checkpoint_path.name}")
            continue

        output_dim = 14 if row.dataset == "ChestMNIST" else 10
        model = LeNet5(num_classes=output_dim).to(DEVICE)
        model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
        model.eval()

        loader, class_names, task_type = build_test_loader(row.dataset, image_size=28, batch_size=int(row.batch_size))

        y_true_batches: list[np.ndarray] = []
        y_pred_batches: list[np.ndarray] = []
        with torch.no_grad():
            for inputs, targets in loader:
                inputs = inputs.to(DEVICE)
                logits = model(inputs)
                if task_type == "single_label":
                    predictions = torch.argmax(logits, dim=1).cpu().numpy()
                    y_true_batches.append(targets.numpy())
                    y_pred_batches.append(predictions)
                else:
                    predictions = (torch.sigmoid(logits) >= 0.35).cpu().numpy().astype(int)
                    y_true_batches.append(targets.numpy().astype(int))
                    y_pred_batches.append(predictions)

        y_true = np.concatenate(y_true_batches, axis=0)
        y_pred = np.concatenate(y_pred_batches, axis=0)

        if task_type == "single_label" and class_names is not None:
            plot_single_label_error_analysis(row.dataset, class_names, y_true, y_pred)
            print(f"[analysis] generated confusion/error plots for {row.dataset}")
        elif class_names is not None:
            plot_chestmnist_error_analysis(class_names, y_true, y_pred)
            print(f"[analysis] generated label-wise plots for {row.dataset}")


def main() -> None:
    """Refresh report assets from available CSV/checkpoint files.

    Args:
        None.

    Returns:
        None.

    Raises:
        FileNotFoundError: If mandatory CSV files are missing.
    """
    history_path = OUTPUT_DIR / "lenet5_history_all.csv"
    summary_path = OUTPUT_DIR / "lenet5_summary.csv"
    if not history_path.exists():
        raise FileNotFoundError(f"Missing history CSV: {history_path}")
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary CSV: {summary_path}")

    history_df = pd.read_csv(history_path)
    summary_df = pd.read_csv(summary_path)

    plot_training_curves(history_df)
    refresh_prediction_analysis(summary_df)
    print(f"[done] refreshed assets into {REPORT_IMG_DIR}")


if __name__ == "__main__":
    main()
