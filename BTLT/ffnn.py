# %% [markdown]
# # FFNN on HOG Features
#
# Notebook nay huan luyen FFNN tren dac trung HOG cho 3 dataset:
# - MNIST
# - Fashion-MNIST
# - ChestMNIST
#
# Thiet ke chay dung 2 split `train/test`, khong dung validation.
# Toan bo anh ket qua duoc luu vao `23127266_report/img/`.
#

# %%
from dataclasses import dataclass, field
from pathlib import Path
import random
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

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300

BASE_DIR = Path.cwd()
IMG_DIR = BASE_DIR / "23127266_report" / "img"
DATA_DIR = BASE_DIR / "data"
IMG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    task_type: str = "single_label"
    hog: HOGConfig = field(default_factory=HOGConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    decision_threshold: float = 0.5
    use_pos_weight: bool = False
    save_confusion: bool = True


DEFAULT_HOG_CONFIG = HOGConfig()
DEFAULT_MODEL_CONFIG = ModelConfig()
DEFAULT_TRAINING_CONFIG = TrainingConfig()

# Dataset-specific presets.
MNIST_EXPERIMENT = ExperimentConfig(
    name="mnist_default",
    dataset_name="MNIST",
    task_type="single_label",
    hog=HOGConfig(
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2",
    ),
    model=ModelConfig(hidden_dims=(128, 64), output_dim=10, dropout=0.0),
    training=TrainingConfig(
        seed=42,
        batch_size=256,
        epochs=20,
        learning_rate=1e-3,
        num_workers=0,
        weight_decay=0.0,
    ),
    decision_threshold=0.5,
    use_pos_weight=False,
    save_confusion=True,
)

FASHION_EXPERIMENT = ExperimentConfig(
    name="fashion_default",
    dataset_name="Fashion-MNIST",
    task_type="single_label",
    hog=HOGConfig(
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2",
    ),
    model=ModelConfig(hidden_dims=(256, 128, 64), output_dim=10, dropout=0.2),
    training=TrainingConfig(
        seed=42,
        batch_size=256,
        epochs=30,
        learning_rate=5e-4,
        num_workers=0,
        weight_decay=1e-4,
    ),
    decision_threshold=0.5,
    use_pos_weight=False,
    save_confusion=True,
)

CHEST_EXPERIMENT = ExperimentConfig(
    name="chest_default",
    dataset_name="ChestMNIST",
    task_type="multi_label",
    hog=HOGConfig(
        orientations=12,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2",
    ),
    model=ModelConfig(hidden_dims=(256, 128, 64, 32), output_dim=14, dropout=0.3),
    training=TrainingConfig(
        seed=42,
        batch_size=512,
        epochs=40,
        learning_rate=3e-4,
        num_workers=0,
        weight_decay=1e-4,
    ),
    decision_threshold=0.35,
    use_pos_weight=True,
    save_confusion=False,
)

# Edit this list to evaluate multiple experiments.
EXPERIMENTS = [
    MNIST_EXPERIMENT,
    FASHION_EXPERIMENT,
    CHEST_EXPERIMENT,
]


def set_seed(seed: int) -> None:
    """Set all random seeds.

    Args:
        seed: Seed value for Python, NumPy, and PyTorch.
    Returns:
        None.
    Raises:
        RuntimeError: Raised if backend configuration fails.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class HOGFFNN(nn.Module):
    """Define a feed-forward neural network for HOG features.

    Args:
        input_dim: Dimension of the HOG input vector.
        hidden_dims: Tuple containing hidden layer sizes.
        num_classes: Number of output units.
        dropout: Dropout probability applied after each hidden layer.
    Returns:
        None.
    Raises:
        ValueError: Raised if hidden_dims is empty.
    """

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
                layers.append(nn.Dropout(p=dropout))
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run a forward pass.

        Args:
            inputs: Batch of HOG features.
        Returns:
            Tensor of logits.
        Raises:
            RuntimeError: Raised if tensor dimensions are incompatible.
        """
        return self.network(inputs)


def preprocess_images(images: np.ndarray) -> np.ndarray:
    """Normalize grayscale images to [0, 1].

    Args:
        images: Raw image array with shape (N, H, W) or (N, H, W, C).
    Returns:
        Normalized grayscale images as float32.
    Raises:
        ValueError: Raised if the input array rank is not supported.
    """
    if images.ndim not in (3, 4):
        raise ValueError("images must have rank 3 or 4.")

    processed = images.astype(np.float32)
    if processed.ndim == 4:
        processed = processed[..., 0]
    processed /= 255.0
    return processed


def _extract_single_hog(image: np.ndarray, hog_config: HOGConfig) -> np.ndarray:
    """Extract one HOG descriptor.

    Args:
        image: One grayscale image with shape (H, W).
        hog_config: Configuration used for HOG extraction.
    Returns:
        One HOG feature vector.
    Raises:
        ValueError: Raised if the image does not have two dimensions.
    """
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
    images: np.ndarray, hog_config: HOGConfig, n_jobs: int = -1
) -> np.ndarray:
    """Extract HOG features for a dataset.

    Args:
        images: Normalized grayscale images.
        hog_config: Configuration used for HOG extraction.
        n_jobs: Number of parallel jobs used by joblib.
    Returns:
        Array of HOG features with shape (N, D).
    Raises:
        RuntimeError: Raised if feature extraction fails.
    """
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
    """Create a PyTorch DataLoader from NumPy arrays.

    Args:
        features: Feature matrix.
        labels: Label array.
        batch_size: Batch size used by the loader.
        shuffle: Whether to shuffle the dataset.
        num_workers: Number of DataLoader workers.
        task_type: Either single_label or multi_label.
    Returns:
        Configured DataLoader instance.
    Raises:
        ValueError: Raised if feature and label sizes do not match.
    """
    if len(features) != len(labels):
        raise ValueError("features and labels must contain the same number of samples.")

    label_dtype = torch.long if task_type == "single_label" else torch.float32
    dataset = TensorDataset(
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(labels, dtype=label_dtype),
    )
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers
    )


def compute_pos_weight(labels: np.ndarray) -> torch.Tensor:
    """Compute positive class weights for multi-label BCE loss.

    Args:
        labels: Multi-label binary matrix with shape (N, C).
    Returns:
        Tensor of positive weights per class.
    Raises:
        ValueError: Raised if labels is not a two-dimensional array.
    """
    if labels.ndim != 2:
        raise ValueError("labels must be a 2D array for multi-label weighting.")

    positives = labels.sum(axis=0)
    negatives = labels.shape[0] - positives
    pos_weight = negatives / np.clip(positives, a_min=1.0, a_max=None)
    return torch.tensor(pos_weight, dtype=torch.float32, device=DEVICE)


def build_criterion(
    experiment: ExperimentConfig, train_labels: np.ndarray
) -> nn.Module:
    """Build the correct loss function for one experiment.

    Args:
        experiment: Experiment configuration.
        train_labels: Training labels used to derive class weights when needed.
    Returns:
        Configured loss module.
    Raises:
        ValueError: Raised if the task type is unsupported.
    """
    if experiment.task_type == "single_label":
        return nn.CrossEntropyLoss()
    if experiment.task_type == "multi_label":
        pos_weight = (
            compute_pos_weight(train_labels) if experiment.use_pos_weight else None
        )
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    raise ValueError(f"Unsupported task_type: {experiment.task_type}")


def predict_from_logits(
    logits: torch.Tensor, experiment: ExperimentConfig
) -> torch.Tensor:
    """Convert model logits into predictions for one task type.

    Args:
        logits: Raw model outputs.
        experiment: Experiment configuration.
    Returns:
        Tensor of predictions.
    Raises:
        ValueError: Raised if the task type is unsupported.
    """
    if experiment.task_type == "single_label":
        return torch.argmax(logits, dim=1)
    if experiment.task_type == "multi_label":
        probabilities = torch.sigmoid(logits)
        return (probabilities >= experiment.decision_threshold).to(torch.int64)
    raise ValueError(f"Unsupported task_type: {experiment.task_type}")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, task_type: str) -> dict:
    """Compute task-aware evaluation metrics.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        task_type: Either single_label or multi_label.
    Returns:
        Dictionary containing accuracy, precision, recall, and f1.
    Raises:
        ValueError: Raised if the arrays are incompatible or task type is unsupported.
    """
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
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    experiment: ExperimentConfig,
) -> dict:
    """Evaluate a model on one dataset split.

    Args:
        model: Trained or training PyTorch model.
        loader: DataLoader for one split.
        criterion: Loss function.
        experiment: Experiment configuration.
    Returns:
        Dictionary containing loss, metrics, targets, and predictions.
    Raises:
        RuntimeError: Raised if forward inference fails.
    """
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
            predictions = predict_from_logits(logits, experiment)
            all_targets.append(labels.cpu().numpy())
            all_predictions.append(predictions.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_predictions)
    metrics = compute_metrics(y_true, y_pred, experiment.task_type)
    metrics["loss"] = total_loss / len(loader.dataset)
    metrics["y_true"] = y_true
    metrics["y_pred"] = y_pred
    return metrics


def plot_training_curves(
    history: pd.DataFrame, experiment_label: str, output_path: Path
) -> None:
    """Plot loss and accuracy curves for train and test splits.

    Args:
        history: DataFrame containing epoch-level metrics.
        experiment_label: Display label for the experiment.
        output_path: Target path for the saved figure.
    Returns:
        None.
    Raises:
        RuntimeError: Raised if the figure cannot be saved.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(
        history["epoch"], history["train_loss"], marker="o", label="Train loss"
    )
    axes[0].plot(history["epoch"], history["test_loss"], marker="o", label="Test loss")
    axes[0].set_title(f"{experiment_label} loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[1].plot(
        history["epoch"], history["train_accuracy"], marker="o", label="Train accuracy"
    )
    axes[1].plot(
        history["epoch"], history["test_accuracy"], marker="o", label="Test accuracy"
    )
    axes[1].set_title(f"{experiment_label} accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    fig.suptitle(f"FFNN on HOG - {experiment_label}")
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
    """Plot and save a confusion matrix for single-label tasks.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        experiment_label: Display label for the experiment.
        split_name: Name of the split.
        output_path: Target path for the saved figure.
    Returns:
        None.
    Raises:
        ValueError: Raised if the labels are not one-dimensional.
    """
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("confusion matrix plotting only supports 1D labels.")

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, cmap="Blues", annot=False, fmt="d", ax=ax)
    ax.set_title(f"{experiment_label} confusion matrix ({split_name})")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_summary_metrics(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Plot grouped bar charts for train and test metrics.

    Args:
        summary_df: DataFrame containing final metrics for all experiments and splits.
        output_path: Target path for the saved figure.
    Returns:
        None.
    Raises:
        ValueError: Raised if the required columns are missing.
    """
    required_columns = {"Experiment", "Split", "Accuracy", "F1-score"}
    if not required_columns.issubset(summary_df.columns):
        raise ValueError("summary_df does not contain the required columns.")

    plot_df = summary_df.copy()
    plot_df["Experiment label"] = (
        plot_df["Experiment"] + "\n(" + plot_df["Dataset"] + ")"
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    sns.barplot(
        data=plot_df, x="Experiment label", y="Accuracy", hue="Split", ax=axes[0]
    )
    axes[0].set_title("Accuracy by split")
    axes[0].set_ylim(0, 1.0)
    axes[0].tick_params(axis="x", rotation=10)

    sns.barplot(
        data=plot_df, x="Experiment label", y="F1-score", hue="Split", ax=axes[1]
    )
    axes[1].set_title("F1-score by split")
    axes[1].set_ylim(0, 1.0)
    axes[1].tick_params(axis="x", rotation=10)

    fig.suptitle("FFNN on HOG - final metrics")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def make_experiment_slug(name: str) -> str:
    """Convert an experiment name into a safe file prefix.

    Args:
        name: Raw experiment name.
    Returns:
        Safe slug string for filenames.
    Raises:
        ValueError: Raised if the generated slug is empty.
    """
    slug = name.lower().replace(" ", "_").replace("-", "_")
    if not slug:
        raise ValueError("experiment name cannot generate an empty slug.")
    return slug


def make_experiment_label(experiment: ExperimentConfig) -> str:
    """Build a readable label for plots and logs.

    Args:
        experiment: Experiment configuration.
    Returns:
        Formatted experiment label.
    Raises:
        ValueError: Raised if the experiment name is empty.
    """
    if not experiment.name:
        raise ValueError("experiment name cannot be empty.")
    return f"{experiment.name} [{experiment.dataset_name}]"


def load_torchvision_data(
    dataset_name: str,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Load one torchvision dataset into NumPy arrays.

    Args:
        dataset_name: Dataset name, either MNIST or Fashion-MNIST.
    Returns:
        Tuple containing (train_images, train_labels) and (test_images, test_labels).
    Raises:
        ValueError: Raised if dataset_name is not supported.
    """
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


def load_chestmnist_data() -> (
    tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
):
    """Load ChestMNIST into NumPy arrays for the original multi-label task.

    Args:
        None.
    Returns:
        Tuple containing train and test images with 14-dimensional binary labels.
    Raises:
        RuntimeError: Raised if the dataset cannot be downloaded or parsed.
    """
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
    """Load one supported dataset by name.

    Args:
        dataset_name: Name of the dataset to load.
    Returns:
        Train and test splits as NumPy arrays.
    Raises:
        ValueError: Raised if the dataset name is not supported.
    """
    if dataset_name == "ChestMNIST":
        return load_chestmnist_data()
    return load_torchvision_data(dataset_name)


def summarize_experiment_configs(experiments: list[ExperimentConfig]) -> pd.DataFrame:
    """Build a compact table describing all configured experiments.

    Args:
        experiments: List of experiment configurations.
    Returns:
        DataFrame describing the experiment plan.
    Raises:
        ValueError: Raised if the experiment list is empty.
    """
    if not experiments:
        raise ValueError("experiments cannot be empty.")

    return pd.DataFrame(
        [
            {
                "Experiment": experiment.name,
                "Dataset": experiment.dataset_name,
                "Task": experiment.task_type,
                "Output dim": experiment.model.output_dim,
                "Hidden dims": str(experiment.model.hidden_dims),
                "Dropout": experiment.model.dropout,
                "Epochs": experiment.training.epochs,
                "Batch size": experiment.training.batch_size,
                "Learning rate": experiment.training.learning_rate,
                "Weight decay": experiment.training.weight_decay,
                "HOG cells": str(experiment.hog.pixels_per_cell),
                "HOG blocks": str(experiment.hog.cells_per_block),
            }
            for experiment in experiments
        ]
    )


def train_one_experiment(
    experiment: ExperimentConfig,
    train_images: np.ndarray,
    train_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train one configured experiment and save all artifacts.

    Args:
        experiment: Experiment configuration.
        train_images: Raw training images.
        train_labels: Training labels.
        test_images: Raw test images.
        test_labels: Test labels.
    Returns:
        Tuple of history and summary data frames.
    Raises:
        RuntimeError: Raised if model training fails.
    """
    set_seed(experiment.training.seed)
    experiment_label = make_experiment_label(experiment)
    experiment_slug = make_experiment_slug(experiment.name)

    print(f"\n=== {experiment_label} ===")
    print("Preprocessing images...")
    train_images = preprocess_images(train_images)
    test_images = preprocess_images(test_images)

    print("Extracting HOG features...")
    train_hog = extract_hog_features(train_images, experiment.hog)
    test_hog = extract_hog_features(test_images, experiment.hog)
    print(f"HOG feature dimension: {train_hog.shape[1]}")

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
                "test_loss": test_metrics["loss"],
                "test_accuracy": test_metrics["accuracy"],
            }
        )
        print(
            f"Epoch {epoch:02d}/{experiment.training.epochs} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"train_acc={train_metrics['accuracy']:.4f} | "
            f"test_loss={test_metrics['loss']:.4f} | "
            f"test_acc={test_metrics['accuracy']:.4f}"
        )

    elapsed_time = time.time() - start_time
    print(f"Training time: {elapsed_time:.2f} seconds")

    train_metrics = evaluate_model(model, train_loader, criterion, experiment)
    test_metrics = evaluate_model(model, test_loader, criterion, experiment)
    history_df = pd.DataFrame(history_rows)

    plot_training_curves(
        history_df, experiment_label, IMG_DIR / f"{experiment_slug}_curves.png"
    )
    if experiment.save_confusion and experiment.task_type == "single_label":
        plot_confusion(
            train_metrics["y_true"],
            train_metrics["y_pred"],
            experiment_label,
            "train",
            IMG_DIR / f"{experiment_slug}_confusion_train.png",
        )
        plot_confusion(
            test_metrics["y_true"],
            test_metrics["y_pred"],
            experiment_label,
            "test",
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
                "Training time (s)": elapsed_time,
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
                "Training time (s)": elapsed_time,
            },
        ]
    )
    return history_df, summary_df


def run_experiments(experiments: list[ExperimentConfig]) -> pd.DataFrame:
    """Run all configured experiments.

    Args:
        experiments: List of experiment configurations.
    Returns:
        Final summary DataFrame for all experiments.
    Raises:
        ValueError: Raised if the experiment list is empty.
    """
    if not experiments:
        raise ValueError("experiments cannot be empty.")

    print(f"Using device: {DEVICE}")
    print(f"Images will be saved to: {IMG_DIR}")
    print("Experiment plan:")
    print(summarize_experiment_configs(experiments).to_string(index=False))

    dataset_cache: dict[
        str, tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    ] = {}
    all_summaries = []

    for experiment in experiments:
        if experiment.dataset_name not in dataset_cache:
            dataset_cache[experiment.dataset_name] = load_dataset(
                experiment.dataset_name
            )
        (train_images, train_labels), (test_images, test_labels) = dataset_cache[
            experiment.dataset_name
        ]

        history_df, summary_df = train_one_experiment(
            experiment,
            train_images,
            train_labels,
            test_images,
            test_labels,
        )
        history_df.to_csv(
            IMG_DIR / f"{make_experiment_slug(experiment.name)}_history.csv",
            index=False,
        )
        all_summaries.append(summary_df)

    summary_df = pd.concat(all_summaries, ignore_index=True)
    summary_df.to_csv(IMG_DIR / "ffnn_hog_summary_metrics.csv", index=False)
    plot_summary_metrics(summary_df, IMG_DIR / "ffnn_hog_summary_metrics.png")
    return summary_df


summary = run_experiments(EXPERIMENTS)
summary
