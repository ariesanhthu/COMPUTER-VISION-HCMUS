from __future__ import annotations

import copy
import time

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from source.data.datasets import build_dataset_bundle, make_dataloaders
from source.models.lenet5 import build_model
from source.settings import DatasetConfig, ProjectPaths
from source.training.metrics import compute_multi_label_metrics, compute_single_label_metrics
from source.training.plots import plot_training_curves, sync_output_pngs
from source.utils import dataset_slug


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    task_type: str,
    threshold: float,
    device: torch.device,
) -> dict[str, float]:
    """Run one training or evaluation epoch.

    Args:
        model: Network being optimized or evaluated.
        loader: DataLoader for the current split.
        criterion: Loss function.
        optimizer: Optimizer for training, or None for evaluation.
        task_type: Either "single_label" or "multi_label".
        threshold: Sigmoid threshold for multi-label prediction.
        device: Device used for tensor computation.

    Returns:
        A dictionary containing average loss and the main metric.

    Raises:
        ValueError: If task_type is unsupported.
    """

    is_train = optimizer is not None
    model.train(is_train)

    running_loss = 0.0
    running_metric = 0.0
    metric_key = "accuracy" if task_type == "single_label" else "macro_f1"

    for images, labels in loader:
        images = images.to(device)

        if task_type == "single_label":
            labels = labels.to(device, dtype=torch.long)
        elif task_type == "multi_label":
            labels = labels.to(device, dtype=torch.float32)
        else:
            raise ValueError(f"Unsupported task type: {task_type}")

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        if task_type == "single_label":
            metrics = compute_single_label_metrics(logits.detach(), labels)
        else:
            metrics = compute_multi_label_metrics(logits.detach(), labels, threshold)

        running_loss += loss.item() * images.size(0)
        running_metric += metrics[metric_key] * images.size(0)

    dataset_size = len(loader.dataset)
    return {
        "loss": running_loss / dataset_size,
        metric_key: running_metric / dataset_size,
    }


def train_one_dataset(
    dataset_name: str,
    cfg: DatasetConfig,
    paths: ProjectPaths,
    device: torch.device,
) -> tuple[pd.DataFrame, dict[str, float], nn.Module]:
    """Train LeNet-5 on one dataset configuration.

    Args:
        dataset_name: Dataset identifier.
        cfg: Hyperparameter configuration.
        paths: Project path configuration.
        device: Device used for training.

    Returns:
        Training history, best test metrics, and the trained model.

    Raises:
        None.
    """

    train_set, val_set, test_set, output_dim, task_type = build_dataset_bundle(dataset_name, cfg, paths)
    train_loader, _val_loader, test_loader = make_dataloaders(train_set, val_set, test_set, cfg)

    model = build_model(output_dim=output_dim, device=device)
    criterion = nn.CrossEntropyLoss() if task_type == "single_label" else nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    history_rows: list[dict[str, float]] = []
    best_state_dict = None
    best_test_score = -float("inf")
    metric_key = "accuracy" if task_type == "single_label" else "macro_f1"

    start_time = time.time()
    for epoch in range(1, cfg.epochs + 1):
        train_metrics = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            task_type=task_type,
            threshold=cfg.threshold,
            device=device,
        )
        test_metrics_epoch = run_one_epoch(
            model=model,
            loader=test_loader,
            criterion=criterion,
            optimizer=None,
            task_type=task_type,
            threshold=cfg.threshold,
            device=device,
        )
        scheduler.step()

        if test_metrics_epoch[metric_key] > best_test_score:
            best_test_score = test_metrics_epoch[metric_key]
            best_state_dict = copy.deepcopy(model.state_dict())

        history_rows.append(
            {
                "dataset": dataset_name,
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                f"train_{metric_key}": train_metrics[metric_key],
                "test_loss": test_metrics_epoch["loss"],
                f"test_{metric_key}": test_metrics_epoch[metric_key],
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

        if epoch % max(1, cfg.epochs // 5) == 0 or epoch == 1:
            print(
                f"[{dataset_name}] Epoch {epoch:02d}/{cfg.epochs} | "
                f"train_loss={train_metrics['loss']:.4f} | "
                f"test_loss={test_metrics_epoch['loss']:.4f} | "
                f"test_{metric_key}={test_metrics_epoch[metric_key]:.4f}"
            )

    model.load_state_dict(best_state_dict)
    test_metrics = run_one_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        optimizer=None,
        task_type=task_type,
        threshold=cfg.threshold,
        device=device,
    )
    test_metrics["train_time_sec"] = time.time() - start_time

    history_df = pd.DataFrame(history_rows)
    return history_df, test_metrics, model


def run_all_datasets(
    configs: dict[str, DatasetConfig],
    paths: ProjectPaths,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train all configured datasets and export history artifacts.

    Args:
        configs: Mapping from dataset name to its configuration.
        paths: Project path configuration.
        device: Device used for training.

    Returns:
        Full history dataframe and summary dataframe.

    Raises:
        None.
    """

    all_histories: list[pd.DataFrame] = []
    summary_rows: list[dict[str, float | str]] = []

    for dataset_name, cfg in configs.items():
        print(f"\n{'=' * 40}\nTraining on: {dataset_name}\n{'=' * 40}")
        history_df, test_metrics, model = train_one_dataset(dataset_name, cfg, paths, device)
        metric_key = "accuracy" if dataset_name in {"MNIST", "Fashion-MNIST"} else "macro_f1"

        model_path = paths.output_dir / f"{dataset_slug(dataset_name)}_lenet5.pt"
        torch.save(model.state_dict(), model_path)

        all_histories.append(history_df)
        summary_rows.append(
            {
                "dataset": dataset_name,
                "epochs": cfg.epochs,
                "batch_size": cfg.batch_size,
                "learning_rate": cfg.learning_rate,
                "weight_decay": cfg.weight_decay,
                "test_loss": test_metrics["loss"],
                "test_metric_name": metric_key,
                "test_metric": test_metrics[metric_key],
                "train_time_sec": test_metrics["train_time_sec"],
                "checkpoint": str(model_path),
            }
        )

    history_all_df = pd.concat(all_histories, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)
    history_all_df.to_csv(paths.output_dir / "lenet5_history_all.csv", index=False)
    summary_df.to_csv(paths.output_dir / "lenet5_summary.csv", index=False)

    plot_training_curves(history_all_df, paths)
    sync_output_pngs(paths)
    return history_all_df, summary_df
