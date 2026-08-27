
# %% [markdown]
# # FFNN on HOG Features - Extended Benchmark Pipeline
#
# File nay mo rong tu ban goc de dap ung cac yeu cau:
# 1. Hien thi anh mau dataset va luu vao thu muc trong path hien tai.
# 2. Train 1 dataset voi nhieu cau hinh de so sanh va tim cau hinh tot nhat.
# 3. Phan tich ket qua train/test, doi chieu voi nhan dinh ban dau tu thong ke dataset.
# 4. De xuat cai tien.
# 5. Tat ca nam trong 1 file code.
#
# Cach dung nhanh:
# - Chinh RUN_MODE = "benchmark_one_dataset" de train nhieu cau hinh tren 1 dataset.
# - Chinh BENCHMARK_DATASET = "MNIST" | "Fashion-MNIST" | "ChestMNIST".
# - Chay file. Moi artifact se duoc luu vao ./ffnn_hog_outputs/
#
# Ghi chu:
# - Neu chua co bai statistic dataset rieng, phan "nhan dinh ban dau" se duoc suy ra
#   tu thong ke class imbalance, do phan tan pixel va do kho bai toan.
# - Voi ChestMNIST, metric chinh de chon best config la test F1-score.
#

# %%
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
import json
import math
import random
import textwrap
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from joblib import Parallel, delayed
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    hamming_loss,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

import medmnist
from medmnist import INFO


# ===== Global style =====
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300

BASE_DIR = Path.cwd()
OUTPUT_DIR = BASE_DIR / "ffnn_hog_outputs"
IMG_DIR = OUTPUT_DIR / "img"
CSV_DIR = OUTPUT_DIR / "csv"
REPORT_DIR = OUTPUT_DIR / "reports"
DATA_DIR = BASE_DIR / "data"

for folder in [OUTPUT_DIR, IMG_DIR, CSV_DIR, REPORT_DIR, DATA_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== User control =====
RUN_MODE = "benchmark_one_dataset"  # "benchmark_one_dataset" | "run_defaults_all"
BENCHMARK_DATASET = "Fashion-MNIST"  # "MNIST" | "Fashion-MNIST" | "ChestMNIST"
TOP_K_BEST = 3


# %%
@dataclass(frozen=True)
class HOGConfig:
    orientations: int = 9
    pixels_per_cell: tuple[int, int] = (8, 8)
    cells_per_block: tuple[int, int] = (2, 2)
    block_norm: str = "L2"


@dataclass(frozen=True)
class ModelConfig:
    hidden_dims: tuple[int, ...] = (128, 64)
    output_dim: int = 10
    dropout: float = 0.0


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    batch_size: int = 256
    epochs: int = 20
    learning_rate: float = 1e-3
    num_workers: int = 0
    weight_decay: float = 0.0


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    dataset_name: str
    task_type: str = "single_label"  # single_label | multi_label
    hog: HOGConfig = field(default_factory=HOGConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    decision_threshold: float = 0.5
    use_pos_weight: bool = False
    save_confusion: bool = True


# %%
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class HOGFFNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...],
        num_classes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one value.")

        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


# %%
def preprocess_images(images: np.ndarray) -> np.ndarray:
    if images.ndim not in (3, 4):
        raise ValueError("images must have rank 3 or 4.")

    processed = images.astype(np.float32)
    if processed.ndim == 4:
        processed = processed[..., 0]
    if processed.max() > 1.0:
        processed /= 255.0
    return processed


def _extract_single_hog(image: np.ndarray, hog_config: HOGConfig) -> np.ndarray:
    if image.ndim != 2:
        raise ValueError("image must be 2D.")

    return hog(
        image,
        orientations=hog_config.orientations,
        pixels_per_cell=hog_config.pixels_per_cell,
        cells_per_block=hog_config.cells_per_block,
        block_norm=hog_config.block_norm,
        feature_vector=True,
    ).astype(np.float32)


def extract_hog_features(
    images: np.ndarray,
    hog_config: HOGConfig,
    n_jobs: int = -1,
) -> np.ndarray:
    features = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_extract_single_hog)(image, hog_config) for image in images
    )
    return np.asarray(features, dtype=np.float32)


def build_dataloader(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    task_type: str,
) -> DataLoader:
    if len(features) != len(labels):
        raise ValueError("features and labels must contain the same number of samples.")

    label_dtype = torch.long if task_type == "single_label" else torch.float32
    dataset = TensorDataset(
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(labels, dtype=label_dtype),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def compute_pos_weight(labels: np.ndarray) -> torch.Tensor:
    if labels.ndim != 2:
        raise ValueError("labels must be 2D for multi-label task.")
    positives = labels.sum(axis=0)
    negatives = labels.shape[0] - positives
    pos_weight = negatives / np.clip(positives, a_min=1.0, a_max=None)
    return torch.tensor(pos_weight, dtype=torch.float32, device=DEVICE)


def build_criterion(experiment: ExperimentConfig, train_labels: np.ndarray) -> nn.Module:
    if experiment.task_type == "single_label":
        return nn.CrossEntropyLoss()
    if experiment.task_type == "multi_label":
        pos_weight = compute_pos_weight(train_labels) if experiment.use_pos_weight else None
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    raise ValueError(f"Unsupported task_type: {experiment.task_type}")


def predict_from_logits(logits: torch.Tensor, experiment: ExperimentConfig) -> torch.Tensor:
    if experiment.task_type == "single_label":
        return torch.argmax(logits, dim=1)
    if experiment.task_type == "multi_label":
        probs = torch.sigmoid(logits)
        return (probs >= experiment.decision_threshold).to(torch.int64)
    raise ValueError(f"Unsupported task_type: {experiment.task_type}")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, task_type: str) -> dict:
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    if task_type == "single_label":
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        )
        accuracy = accuracy_score(y_true, y_pred)
    elif task_type == "multi_label":
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
        accuracy = 1.0 - hamming_loss(y_true, y_pred)
    else:
        raise ValueError(f"Unsupported task_type: {task_type}")

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    experiment: ExperimentConfig,
) -> dict:
    model.eval()
    total_loss = 0.0
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for features, labels in loader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)
            logits = model(features)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            preds = predict_from_logits(logits, experiment)
            all_targets.append(labels.cpu().numpy())
            all_predictions.append(preds.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_predictions)

    metrics = compute_metrics(y_true, y_pred, experiment.task_type)
    metrics["loss"] = float(total_loss / len(loader.dataset))
    metrics["y_true"] = y_true
    metrics["y_pred"] = y_pred
    return metrics


# %%
def make_slug(text: str) -> str:
    text = text.strip().lower().replace(" ", "_").replace("-", "_")
    if not text:
        raise ValueError("empty slug")
    return text


def load_torchvision_data(
    dataset_name: str,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    dataset_map = {
        "MNIST": datasets.MNIST,
        "Fashion-MNIST": datasets.FashionMNIST,
    }
    if dataset_name not in dataset_map:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    dataset_class = dataset_map[dataset_name]
    train_dataset = dataset_class(root=str(DATA_DIR), train=True, download=True)
    test_dataset = dataset_class(root=str(DATA_DIR), train=False, download=True)
    return (train_dataset.data.numpy(), train_dataset.targets.numpy()), (
        test_dataset.data.numpy(),
        test_dataset.targets.numpy(),
    )


def load_chestmnist_data() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    data_flag = "chestmnist"
    info = INFO[data_flag]
    data_class = getattr(medmnist, info["python_class"])

    chest_train = data_class(split="train", download=True, root=str(DATA_DIR))
    chest_test = data_class(split="test", download=True, root=str(DATA_DIR))

    train_labels = chest_train.labels.astype(np.float32)
    test_labels = chest_test.labels.astype(np.float32)
    return (chest_train.imgs, train_labels), (chest_test.imgs, test_labels)


def load_dataset(
    dataset_name: str,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    if dataset_name == "ChestMNIST":
        return load_chestmnist_data()
    return load_torchvision_data(dataset_name)


# %%
def get_class_names(dataset_name: str) -> list[str]:
    if dataset_name == "MNIST":
        return [str(i) for i in range(10)]
    if dataset_name == "Fashion-MNIST":
        return [
            "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
            "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
        ]
    if dataset_name == "ChestMNIST":
        return INFO["chestmnist"]["label"]
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def save_dataset_preview(
    dataset_name: str,
    images: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    num_examples: int = 16,
    seed: int = 42,
) -> None:
    set_seed(seed)
    images = preprocess_images(images)
    n = min(num_examples, len(images))
    indices = np.random.choice(len(images), size=n, replace=False)
    class_names = get_class_names(dataset_name)

    cols = 4
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.array(axes).reshape(-1)

    for ax in axes[n:]:
        ax.axis("off")

    for ax, idx in zip(axes[:n], indices):
        ax.imshow(images[idx], cmap="gray")
        if labels.ndim == 1:
            label_text = class_names[int(labels[idx])]
        else:
            active = np.where(labels[idx] > 0)[0]
            label_text = ", ".join(class_names[i] for i in active[:3]) if len(active) else "No finding"
        ax.set_title(textwrap.fill(label_text, width=18), fontsize=9)
        ax.axis("off")

    fig.suptitle(f"Sample images - {dataset_name}")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(
    dataset_name: str,
    labels: np.ndarray,
    output_path: Path,
) -> pd.DataFrame:
    class_names = get_class_names(dataset_name)

    if labels.ndim == 1:
        counts = pd.Series(labels).value_counts().sort_index()
        df = pd.DataFrame({
            "class_index": counts.index,
            "class_name": [class_names[int(i)] for i in counts.index],
            "count": counts.values,
        })
    else:
        counts = labels.sum(axis=0)
        df = pd.DataFrame({
            "class_index": np.arange(labels.shape[1]),
            "class_name": class_names,
            "count": counts.astype(int),
        })

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.barplot(data=df, x="class_name", y="count", ax=ax)
    ax.set_title(f"Class distribution - {dataset_name}")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return df


def summarize_dataset_statistics(
    dataset_name: str,
    train_images: np.ndarray,
    train_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
) -> pd.DataFrame:
    train_images_proc = preprocess_images(train_images)
    test_images_proc = preprocess_images(test_images)

    stats = {
        "dataset": dataset_name,
        "train_samples": int(len(train_images_proc)),
        "test_samples": int(len(test_images_proc)),
        "image_height": int(train_images_proc.shape[1]),
        "image_width": int(train_images_proc.shape[2]),
        "train_pixel_mean": float(train_images_proc.mean()),
        "train_pixel_std": float(train_images_proc.std()),
        "test_pixel_mean": float(test_images_proc.mean()),
        "test_pixel_std": float(test_images_proc.std()),
    }

    if train_labels.ndim == 1:
        class_counts = pd.Series(train_labels).value_counts()
        stats["num_classes"] = int(class_counts.shape[0])
        stats["imbalance_ratio_train"] = float(class_counts.max() / class_counts.min())
        stats["task_type"] = "single_label"
    else:
        positive_counts = train_labels.sum(axis=0)
        positive_counts_nonzero = positive_counts[positive_counts > 0]
        stats["num_classes"] = int(train_labels.shape[1])
        stats["imbalance_ratio_train"] = float(
            positive_counts_nonzero.max() / max(positive_counts_nonzero.min(), 1.0)
        ) if len(positive_counts_nonzero) else float("nan")
        stats["label_cardinality_train"] = float(train_labels.sum(axis=1).mean())
        stats["task_type"] = "multi_label"

    return pd.DataFrame([stats])


# %%
def plot_training_curves(history: pd.DataFrame, experiment_label: str, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history["epoch"], history["train_loss"], marker="o", label="Train loss")
    axes[0].plot(history["epoch"], history["test_loss"], marker="o", label="Test loss")
    axes[0].set_title(f"{experiment_label} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(history["epoch"], history["train_accuracy"], marker="o", label="Train acc")
    axes[1].plot(history["epoch"], history["test_accuracy"], marker="o", label="Test acc")
    axes[1].set_title(f"{experiment_label} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    experiment_label: str,
    split_name: str,
    output_path: Path,
) -> None:
    if y_true.ndim != 1 or y_pred.ndim != 1:
        return

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, cmap="Blues", annot=False, fmt="d", ax=ax)
    ax.set_title(f"{experiment_label} - Confusion ({split_name})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_comparison(
    final_test_df: pd.DataFrame,
    output_path: Path,
    primary_metric: str,
) -> None:
    plot_df = final_test_df.copy().sort_values(primary_metric, ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    sns.barplot(data=plot_df, x="Experiment", y=primary_metric, ax=axes[0])
    axes[0].set_title(f"Comparison by {primary_metric}")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].set_ylim(0, 1)

    sns.barplot(data=plot_df, x="Experiment", y="Training time (s)", ax=axes[1])
    axes[1].set_title("Training time")
    axes[1].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_topk_curves(
    histories: dict[str, pd.DataFrame],
    best_names: list[str],
    output_path: Path,
    metric_column: str = "test_accuracy",
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for name in best_names:
        history = histories[name]
        ax.plot(history["epoch"], history[metric_column], marker="o", label=name)
    ax.set_title(f"Top-{len(best_names)} configs by {metric_column}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric_column)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# %%
def train_one_experiment(
    experiment: ExperimentConfig,
    train_images: np.ndarray,
    train_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    set_seed(experiment.training.seed)
    experiment_slug = make_slug(experiment.name)

    print(f"\n=== {experiment.name} | {experiment.dataset_name} ===")
    train_images = preprocess_images(train_images)
    test_images = preprocess_images(test_images)

    print("Extracting HOG features...")
    train_hog = extract_hog_features(train_images, experiment.hog)
    test_hog = extract_hog_features(test_images, experiment.hog)
    print(f"HOG dim: {train_hog.shape[1]}")

    scaler = StandardScaler()
    train_hog = scaler.fit_transform(train_hog).astype(np.float32)
    test_hog = scaler.transform(test_hog).astype(np.float32)

    train_loader = build_dataloader(
        train_hog,
        train_labels,
        batch_size=experiment.training.batch_size,
        shuffle=True,
        num_workers=experiment.training.num_workers,
        task_type=experiment.task_type,
    )
    test_loader = build_dataloader(
        test_hog,
        test_labels,
        batch_size=experiment.training.batch_size,
        shuffle=False,
        num_workers=experiment.training.num_workers,
        task_type=experiment.task_type,
    )

    model = HOGFFNN(
        input_dim=train_hog.shape[1],
        hidden_dims=experiment.model.hidden_dims,
        num_classes=experiment.model.output_dim,
        dropout=experiment.model.dropout,
    ).to(DEVICE)

    criterion = build_criterion(experiment, train_labels)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=experiment.training.learning_rate,
        weight_decay=experiment.training.weight_decay,
    )

    history_rows = []
    start_time = time.time()

    for epoch in range(1, experiment.training.epochs + 1):
        model.train()
        for features, labels in train_loader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        train_metrics = evaluate_model(model, train_loader, criterion, experiment)
        test_metrics = evaluate_model(model, test_loader, criterion, experiment)

        history_rows.append(
            {
                "Experiment": experiment.name,
                "Dataset": experiment.dataset_name,
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_precision": train_metrics["precision"],
                "train_recall": train_metrics["recall"],
                "train_f1": train_metrics["f1"],
                "test_loss": test_metrics["loss"],
                "test_accuracy": test_metrics["accuracy"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
            }
        )

        print(
            f"Epoch {epoch:02d}/{experiment.training.epochs} | "
            f"train_acc={train_metrics['accuracy']:.4f} | "
            f"test_acc={test_metrics['accuracy']:.4f} | "
            f"train_f1={train_metrics['f1']:.4f} | "
            f"test_f1={test_metrics['f1']:.4f}"
        )

    elapsed = time.time() - start_time

    train_metrics = evaluate_model(model, train_loader, criterion, experiment)
    test_metrics = evaluate_model(model, test_loader, criterion, experiment)
    history_df = pd.DataFrame(history_rows)

    plot_training_curves(
        history_df,
        experiment.name,
        IMG_DIR / f"{experiment_slug}_curves.png",
    )

    if experiment.save_confusion and experiment.task_type == "single_label":
        plot_confusion(
            train_metrics["y_true"], train_metrics["y_pred"],
            experiment.name, "train",
            IMG_DIR / f"{experiment_slug}_confusion_train.png",
        )
        plot_confusion(
            test_metrics["y_true"], test_metrics["y_pred"],
            experiment.name, "test",
            IMG_DIR / f"{experiment_slug}_confusion_test.png",
        )

    summary_df = pd.DataFrame(
        [
            {
                "Experiment": experiment.name,
                "Dataset": experiment.dataset_name,
                "Split": "Train",
                "Loss": train_metrics["loss"],
                "Accuracy": train_metrics["accuracy"],
                "Precision": train_metrics["precision"],
                "Recall": train_metrics["recall"],
                "F1-score": train_metrics["f1"],
                "Training time (s)": elapsed,
                "HOG": str(asdict(experiment.hog)),
                "Model": str(asdict(experiment.model)),
                "Training": str(asdict(experiment.training)),
                "decision_threshold": experiment.decision_threshold,
                "use_pos_weight": experiment.use_pos_weight,
            },
            {
                "Experiment": experiment.name,
                "Dataset": experiment.dataset_name,
                "Split": "Test",
                "Loss": test_metrics["loss"],
                "Accuracy": test_metrics["accuracy"],
                "Precision": test_metrics["precision"],
                "Recall": test_metrics["recall"],
                "F1-score": test_metrics["f1"],
                "Training time (s)": elapsed,
                "HOG": str(asdict(experiment.hog)),
                "Model": str(asdict(experiment.model)),
                "Training": str(asdict(experiment.training)),
                "decision_threshold": experiment.decision_threshold,
                "use_pos_weight": experiment.use_pos_weight,
            },
        ]
    )

    history_df.to_csv(CSV_DIR / f"{experiment_slug}_history.csv", index=False)
    summary_df.to_csv(CSV_DIR / f"{experiment_slug}_summary.csv", index=False)
    return history_df, summary_df


# %%
def build_default_experiments() -> list[ExperimentConfig]:
    return [
        ExperimentConfig(
            name="mnist_default",
            dataset_name="MNIST",
            task_type="single_label",
            hog=HOGConfig(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2"),
            model=ModelConfig(hidden_dims=(128, 64), output_dim=10, dropout=0.0),
            training=TrainingConfig(seed=42, batch_size=256, epochs=20, learning_rate=1e-3, num_workers=0, weight_decay=0.0),
            decision_threshold=0.5,
            use_pos_weight=False,
            save_confusion=True,
        ),
        ExperimentConfig(
            name="fashion_default",
            dataset_name="Fashion-MNIST",
            task_type="single_label",
            hog=HOGConfig(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2"),
            model=ModelConfig(hidden_dims=(256, 128, 64), output_dim=10, dropout=0.2),
            training=TrainingConfig(seed=42, batch_size=256, epochs=30, learning_rate=5e-4, num_workers=0, weight_decay=1e-4),
            decision_threshold=0.5,
            use_pos_weight=False,
            save_confusion=True,
        ),
        ExperimentConfig(
            name="chest_default",
            dataset_name="ChestMNIST",
            task_type="multi_label",
            hog=HOGConfig(orientations=12, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2"),
            model=ModelConfig(hidden_dims=(256, 128, 64, 32), output_dim=14, dropout=0.3),
            training=TrainingConfig(seed=42, batch_size=512, epochs=40, learning_rate=3e-4, num_workers=0, weight_decay=1e-4),
            decision_threshold=0.35,
            use_pos_weight=True,
            save_confusion=False,
        ),
    ]


def build_benchmark_experiments(dataset_name: str) -> list[ExperimentConfig]:
    if dataset_name == "MNIST":
        return [
            ExperimentConfig(
                name="mnist_cfg_1_baseline",
                dataset_name=dataset_name,
                task_type="single_label",
                hog=HOGConfig(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2"),
                model=ModelConfig(hidden_dims=(128, 64), output_dim=10, dropout=0.0),
                training=TrainingConfig(seed=42, batch_size=256, epochs=15, learning_rate=1e-3, weight_decay=0.0),
            ),
            ExperimentConfig(
                name="mnist_cfg_2_deeper",
                dataset_name=dataset_name,
                task_type="single_label",
                hog=HOGConfig(orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2"),
                model=ModelConfig(hidden_dims=(256, 128, 64), output_dim=10, dropout=0.1),
                training=TrainingConfig(seed=42, batch_size=256, epochs=20, learning_rate=7e-4, weight_decay=1e-4),
            ),
            ExperimentConfig(
                name="mnist_cfg_3_compact",
                dataset_name=dataset_name,
                task_type="single_label",
                hog=HOGConfig(orientations=6, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2"),
                model=ModelConfig(hidden_dims=(64, 32), output_dim=10, dropout=0.0),
                training=TrainingConfig(seed=42, batch_size=512, epochs=15, learning_rate=1.5e-3, weight_decay=0.0),
            ),
            ExperimentConfig(
                name="mnist_cfg_4_fine_hog",
                dataset_name=dataset_name,
                task_type="single_label",
                hog=HOGConfig(orientations=12, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2"),
                model=ModelConfig(hidden_dims=(256, 128), output_dim=10, dropout=0.1),
                training=TrainingConfig(seed=42, batch_size=256, epochs=20, learning_rate=5e-4, weight_decay=1e-4),
            ),
        ]

    if dataset_name == "Fashion-MNIST":
        return [
            ExperimentConfig(
                name="fashion_cfg_1_baseline",
                dataset_name=dataset_name,
                task_type="single_label",
                hog=HOGConfig(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2"),
                model=ModelConfig(hidden_dims=(256, 128, 64), output_dim=10, dropout=0.2),
                training=TrainingConfig(seed=42, batch_size=256, epochs=25, learning_rate=5e-4, weight_decay=1e-4),
            ),
            ExperimentConfig(
                name="fashion_cfg_2_deeper",
                dataset_name=dataset_name,
                task_type="single_label",
                hog=HOGConfig(orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2"),
                model=ModelConfig(hidden_dims=(512, 256, 128, 64), output_dim=10, dropout=0.3),
                training=TrainingConfig(seed=42, batch_size=256, epochs=30, learning_rate=3e-4, weight_decay=1e-4),
            ),
            ExperimentConfig(
                name="fashion_cfg_3_less_dropout",
                dataset_name=dataset_name,
                task_type="single_label",
                hog=HOGConfig(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2"),
                model=ModelConfig(hidden_dims=(256, 128, 64), output_dim=10, dropout=0.1),
                training=TrainingConfig(seed=42, batch_size=256, epochs=25, learning_rate=7e-4, weight_decay=5e-5),
            ),
            ExperimentConfig(
                name="fashion_cfg_4_fine_hog",
                dataset_name=dataset_name,
                task_type="single_label",
                hog=HOGConfig(orientations=12, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2"),
                model=ModelConfig(hidden_dims=(256, 128, 64), output_dim=10, dropout=0.25),
                training=TrainingConfig(seed=42, batch_size=256, epochs=30, learning_rate=3e-4, weight_decay=1e-4),
            ),
            ExperimentConfig(
                name="fashion_cfg_5_fast_compact",
                dataset_name=dataset_name,
                task_type="single_label",
                hog=HOGConfig(orientations=8, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2"),
                model=ModelConfig(hidden_dims=(128, 64), output_dim=10, dropout=0.1),
                training=TrainingConfig(seed=42, batch_size=512, epochs=20, learning_rate=1e-3, weight_decay=0.0),
            ),
        ]

    if dataset_name == "ChestMNIST":
        return [
            ExperimentConfig(
                name="chest_cfg_1_baseline",
                dataset_name=dataset_name,
                task_type="multi_label",
                hog=HOGConfig(orientations=12, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2"),
                model=ModelConfig(hidden_dims=(256, 128, 64, 32), output_dim=14, dropout=0.3),
                training=TrainingConfig(seed=42, batch_size=512, epochs=25, learning_rate=3e-4, weight_decay=1e-4),
                decision_threshold=0.35,
                use_pos_weight=True,
                save_confusion=False,
            ),
            ExperimentConfig(
                name="chest_cfg_2_lower_threshold",
                dataset_name=dataset_name,
                task_type="multi_label",
                hog=HOGConfig(orientations=12, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2"),
                model=ModelConfig(hidden_dims=(256, 128, 64, 32), output_dim=14, dropout=0.3),
                training=TrainingConfig(seed=42, batch_size=512, epochs=25, learning_rate=3e-4, weight_decay=1e-4),
                decision_threshold=0.30,
                use_pos_weight=True,
                save_confusion=False,
            ),
            ExperimentConfig(
                name="chest_cfg_3_coarser_hog",
                dataset_name=dataset_name,
                task_type="multi_label",
                hog=HOGConfig(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2"),
                model=ModelConfig(hidden_dims=(256, 128, 64), output_dim=14, dropout=0.25),
                training=TrainingConfig(seed=42, batch_size=512, epochs=20, learning_rate=5e-4, weight_decay=1e-4),
                decision_threshold=0.35,
                use_pos_weight=True,
                save_confusion=False,
            ),
            ExperimentConfig(
                name="chest_cfg_4_deeper",
                dataset_name=dataset_name,
                task_type="multi_label",
                hog=HOGConfig(orientations=12, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2"),
                model=ModelConfig(hidden_dims=(512, 256, 128, 64), output_dim=14, dropout=0.35),
                training=TrainingConfig(seed=42, batch_size=512, epochs=30, learning_rate=2e-4, weight_decay=2e-4),
                decision_threshold=0.35,
                use_pos_weight=True,
                save_confusion=False,
            ),
        ]

    raise ValueError(f"Unsupported dataset: {dataset_name}")


# %%
def primary_metric_for_dataset(dataset_name: str) -> str:
    return "F1-score" if dataset_name == "ChestMNIST" else "Accuracy"


def narrative_hypothesis_from_stats(stats_row: pd.Series) -> list[str]:
    hypotheses = []
    if stats_row["task_type"] == "single_label":
        if stats_row["imbalance_ratio_train"] < 1.5:
            hypotheses.append("Dataset kha can bang giua cac lop, nen metric Accuracy va F1 du kien gan nhau.")
        else:
            hypotheses.append("Dataset co dau hieu mat can bang, nen F1 co y nghia hon Accuracy khi so sanh cau hinh.")
        if stats_row["train_pixel_std"] < 0.25:
            hypotheses.append("Do tuong phan/pixel variance khong qua cao, HOG co the trich duoc bien dang on dinh.")
        else:
            hypotheses.append("Do phan tan pixel cao, bai toan co the kho hon va nhay cam voi cau hinh HOG.")
    else:
        hypotheses.append("Day la bai toan multi-label va mat can bang label rat de xay ra, nen chi nhin Accuracy la chua du.")
        hypotheses.append("Can uu tien F1-score, pos_weight va nguong decision_threshold hon la chi tang do sau mang.")
    return hypotheses


def choose_best_config(summary_df: pd.DataFrame, dataset_name: str) -> tuple[pd.DataFrame, pd.Series]:
    metric = primary_metric_for_dataset(dataset_name)
    test_df = summary_df[summary_df["Split"] == "Test"].copy()
    test_df = test_df.sort_values([metric, "F1-score", "Accuracy"], ascending=False).reset_index(drop=True)
    best_row = test_df.iloc[0]
    return test_df, best_row


def build_analysis_report(
    dataset_stats_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    best_row: pd.Series,
    dataset_name: str,
) -> str:
    stats_row = dataset_stats_df.iloc[0]
    metric = primary_metric_for_dataset(dataset_name)

    test_df = summary_df[summary_df["Split"] == "Test"].copy().sort_values(metric, ascending=False)
    train_df = summary_df[summary_df["Split"] == "Train"].copy().set_index("Experiment")
    generalization_rows = []
    for _, row in test_df.iterrows():
        exp = row["Experiment"]
        train_row = train_df.loc[exp]
        acc_gap = float(train_row["Accuracy"] - row["Accuracy"])
        f1_gap = float(train_row["F1-score"] - row["F1-score"])
        generalization_rows.append(
            f"- {exp}: gap Accuracy = {acc_gap:.4f}, gap F1 = {f1_gap:.4f}"
        )

    hypotheses = narrative_hypothesis_from_stats(stats_row)
    best_exp = best_row["Experiment"]

    if dataset_name == "ChestMNIST":
        conclusion = (
            f"Cau hinh tot nhat la **{best_exp}** theo Test {metric} = {best_row[metric]:.4f}. "
            "Voi bai toan multi-label, ket qua nay hop ly neu cau hinh co pos_weight "
            "va decision threshold phu hop, vi cac label hiem thuong lam Accuracy trong co ve cao "
            "nhung F1 lai khong cao."
        )
    else:
        conclusion = (
            f"Cau hinh tot nhat la **{best_exp}** theo Test {metric} = {best_row[metric]:.4f}. "
            "Neu cau hinh thang nho HOG chi tiet hon hoac mang sau hon, dieu nay phu hop voi ky vong "
            "rang dataset can phan biet bien/cau truc tinh te se huong loi tu dac trung gradient chi tiet."
        )

    improvement_list = [
        "Them validation split hoac cross-validation thay vi chi train/test de chon cau hinh khach quan hon.",
        "Them early stopping va learning-rate scheduler de giam overfitting va rut ngan thoi gian train.",
        "Tune he thong HOG co he thong hon (orientations, pixels_per_cell, cells_per_block) bang grid search/bayesian search.",
        "Voi ChestMNIST, thu threshold tuning theo tung lop thay vi mot nguong chung cho tat ca label.",
        "Thu BatchNorm, residual MLP, focal loss hoac class-balanced loss cho dataset kho / mat can bang.",
        "So sanh HOG+FFNN voi CNN nho de kiem tra gioi han bieu dien cua dac trung thu cong.",
    ]

    report = f"""# Training Analysis Report - {dataset_name}

## 1. Dataset statistics
- Train samples: {int(stats_row['train_samples'])}
- Test samples: {int(stats_row['test_samples'])}
- Image size: {int(stats_row['image_height'])}x{int(stats_row['image_width'])}
- Train pixel mean/std: {stats_row['train_pixel_mean']:.4f} / {stats_row['train_pixel_std']:.4f}
- Task type: {stats_row['task_type']}
- Number of classes: {int(stats_row['num_classes'])}
- Imbalance ratio (train): {stats_row['imbalance_ratio_train']:.4f}
{"- Label cardinality (train): " + f"{stats_row['label_cardinality_train']:.4f}" if 'label_cardinality_train' in stats_row.index else ""}

## 2. Nhan dinh ban dau (suy ra tu statistic dataset)
{chr(10).join(f"- {h}" for h in hypotheses)}

## 3. Ket qua benchmark
- Metric chinh de chon cau hinh tot nhat: **{metric}**
- So cau hinh da train: {summary_df['Experiment'].nunique()}
- Cau hinh tot nhat: **{best_exp}**
- Test Accuracy: {best_row['Accuracy']:.4f}
- Test Precision: {best_row['Precision']:.4f}
- Test Recall: {best_row['Recall']:.4f}
- Test F1-score: {best_row['F1-score']:.4f}
- Training time: {best_row['Training time (s)']:.2f} s

## 4. Phan tich train/test
{chr(10).join(generalization_rows)}

### Danh gia tong quan
{conclusion}

## 5. Ket qua co dung voi nhan dinh ban dau khong?
- **Co, o muc do tong quat**, neu cau hinh tot nhat phu hop voi do kho/imbalance cua dataset.
- Neu gap train-test lon, nhan dinh "dataset kho hon" hoac "mo hinh dang overfit" la phu hop.
- Neu config nhe gan bang config sau hon, dataset co the khong can mo hinh qua phuc tap; gioi han co the nam o dac trung HOG hon la o FFNN.

## 6. De xuat cai tien
{chr(10).join(f"- {item}" for item in improvement_list)}

## 7. File artifact
- Preview sample images: `img/{make_slug(dataset_name)}_samples.png`
- Class distribution: `img/{make_slug(dataset_name)}_class_distribution.png`
- Benchmark comparison: `img/{make_slug(dataset_name)}_benchmark_comparison.png`
- Top-k curves: `img/{make_slug(dataset_name)}_topk_curves.png`
- Bang tong hop metric: `csv/{make_slug(dataset_name)}_benchmark_summary.csv`
"""
    return report


# %%
def benchmark_one_dataset(dataset_name: str) -> dict:
    print(f"Using device: {DEVICE}")
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"Benchmark dataset: {dataset_name}")

    (train_images, train_labels), (test_images, test_labels) = load_dataset(dataset_name)

    dataset_slug = make_slug(dataset_name)
    save_dataset_preview(
        dataset_name,
        train_images,
        train_labels,
        IMG_DIR / f"{dataset_slug}_samples.png",
        num_examples=16,
        seed=42,
    )
    class_dist_df = plot_class_distribution(
        dataset_name,
        train_labels,
        IMG_DIR / f"{dataset_slug}_class_distribution.png",
    )
    class_dist_df.to_csv(CSV_DIR / f"{dataset_slug}_class_distribution.csv", index=False)

    dataset_stats_df = summarize_dataset_statistics(
        dataset_name,
        train_images,
        train_labels,
        test_images,
        test_labels,
    )
    dataset_stats_df.to_csv(CSV_DIR / f"{dataset_slug}_dataset_stats.csv", index=False)

    experiments = build_benchmark_experiments(dataset_name)
    histories: dict[str, pd.DataFrame] = {}
    all_summary = []

    for experiment in experiments:
        history_df, summary_df = train_one_experiment(
            experiment, train_images, train_labels, test_images, test_labels
        )
        histories[experiment.name] = history_df
        all_summary.append(summary_df)

    benchmark_summary_df = pd.concat(all_summary, ignore_index=True)
    benchmark_summary_df.to_csv(CSV_DIR / f"{dataset_slug}_benchmark_summary.csv", index=False)

    final_test_df, best_row = choose_best_config(benchmark_summary_df, dataset_name)
    final_test_df.to_csv(CSV_DIR / f"{dataset_slug}_benchmark_test_sorted.csv", index=False)

    metric = primary_metric_for_dataset(dataset_name)
    plot_benchmark_comparison(
        final_test_df,
        IMG_DIR / f"{dataset_slug}_benchmark_comparison.png",
        primary_metric=metric,
    )

    best_names = final_test_df.head(TOP_K_BEST)["Experiment"].tolist()
    plot_topk_curves(
        histories,
        best_names,
        IMG_DIR / f"{dataset_slug}_topk_curves.png",
        metric_column="test_accuracy",
    )

    report_text = build_analysis_report(
        dataset_stats_df=dataset_stats_df,
        summary_df=benchmark_summary_df,
        best_row=best_row,
        dataset_name=dataset_name,
    )
    report_path = REPORT_DIR / f"{dataset_slug}_analysis_report.md"
    report_path.write_text(report_text, encoding="utf-8")

    manifest = {
        "dataset": dataset_name,
        "primary_metric": metric,
        "best_experiment": best_row["Experiment"],
        "best_test_accuracy": float(best_row["Accuracy"]),
        "best_test_f1": float(best_row["F1-score"]),
        "report_path": str(report_path),
        "output_dir": str(OUTPUT_DIR),
    }
    (REPORT_DIR / f"{dataset_slug}_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== BENCHMARK DONE ===")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return {
        "dataset_stats_df": dataset_stats_df,
        "benchmark_summary_df": benchmark_summary_df,
        "final_test_df": final_test_df,
        "best_row": best_row,
        "report_text": report_text,
    }


def run_defaults_all() -> pd.DataFrame:
    experiments = build_default_experiments()
    dataset_cache: dict[str, tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]] = {}
    all_summary = []

    for experiment in experiments:
        if experiment.dataset_name not in dataset_cache:
            dataset_cache[experiment.dataset_name] = load_dataset(experiment.dataset_name)

        (train_images, train_labels), (test_images, test_labels) = dataset_cache[experiment.dataset_name]
        history_df, summary_df = train_one_experiment(
            experiment, train_images, train_labels, test_images, test_labels
        )
        history_df.to_csv(CSV_DIR / f"{make_slug(experiment.name)}_history.csv", index=False)
        all_summary.append(summary_df)

    summary_df = pd.concat(all_summary, ignore_index=True)
    summary_df.to_csv(CSV_DIR / "all_default_summary.csv", index=False)
    return summary_df


# %%
if __name__ == "__main__":
    if RUN_MODE == "benchmark_one_dataset":
        results = benchmark_one_dataset(BENCHMARK_DATASET)
        print(results["final_test_df"][["Experiment", "Accuracy", "F1-score", "Training time (s)"]].head())
    elif RUN_MODE == "run_defaults_all":
        summary = run_defaults_all()
        print(summary)
    else:
        raise ValueError(f"Unsupported RUN_MODE: {RUN_MODE}")
