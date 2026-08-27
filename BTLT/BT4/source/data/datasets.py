from __future__ import annotations

from typing import Callable

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, random_split
from torchvision import datasets, transforms

from source.settings import DatasetConfig, ProjectPaths

try:
    import medmnist
    from medmnist import INFO
except ImportError as exc:  # pragma: no cover
    raise ImportError("Please install medmnist with: pip install medmnist") from exc


class EmptyValidationDataset(Dataset):
    """Represent an empty validation set.

    Args:
        None.

    Returns:
        None.

    Raises:
        None.
    """

    def __len__(self) -> int:
        """Return the dataset length.

        Args:
            None.

        Returns:
            Always returns zero.

        Raises:
            None.
        """

        return 0

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Raise because this dataset is intentionally empty.

        Args:
            index: Unused sample index.

        Returns:
            Never returns.

        Raises:
            IndexError: Always raised because the dataset is empty.
        """

        raise IndexError(f"Empty validation dataset. Invalid index: {index}")


class ChestMNISTDatasetWrapper(Dataset):
    """Wrap ChestMNIST labels into float tensors.

    Args:
        base_dataset: Original MedMNIST dataset.

    Returns:
        None.

    Raises:
        None.
    """

    def __init__(self, base_dataset: Dataset) -> None:
        """Store the wrapped dataset.

        Args:
            base_dataset: Original MedMNIST dataset.

        Returns:
            None.

        Raises:
            None.
        """

        self.base_dataset = base_dataset

    def __len__(self) -> int:
        """Return the dataset length.

        Args:
            None.

        Returns:
            Number of samples.

        Raises:
            None.
        """

        return len(self.base_dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one sample with a float label tensor.

        Args:
            index: Sample index.

        Returns:
            An image tensor and a float label tensor.

        Raises:
            None.
        """

        image, label = self.base_dataset[index]
        label_tensor = torch.as_tensor(label, dtype=torch.float32).view(-1)
        return image, label_tensor


def build_mnist_or_fashion_bundle(
    dataset_ctor: Callable,
    cfg: DatasetConfig,
    paths: ProjectPaths,
) -> tuple[Dataset, Dataset, Dataset, int, str]:
    """Build datasets for a single-label classification task.

    Args:
        dataset_ctor: Torchvision dataset constructor.
        cfg: Dataset configuration.
        paths: Project path configuration.

    Returns:
        Train dataset, validation dataset, test dataset, class count, and task type.

    Raises:
        None.
    """

    train_transform = transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.RandomAffine(degrees=8, translate=(0.05, 0.05)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
        ]
    )

    train_full = dataset_ctor(root=paths.data_dir, train=True, download=True, transform=train_transform)
    test_set = dataset_ctor(root=paths.data_dir, train=False, download=True, transform=eval_transform)

    val_size = int(len(train_full) * cfg.val_ratio)
    if val_size <= 0:
        train_set, val_set = train_full, EmptyValidationDataset()
    else:
        train_size = len(train_full) - val_size
        train_set, val_set = random_split(
            train_full,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42),
        )

    return train_set, val_set, test_set, 10, "single_label"


def build_chestmnist_bundle(cfg: DatasetConfig, paths: ProjectPaths) -> tuple[Dataset, Dataset, Dataset, int, str]:
    """Build datasets for the ChestMNIST multi-label task.

    Args:
        cfg: Dataset configuration.
        paths: Project path configuration.

    Returns:
        Train dataset, validation dataset, test dataset, class count, and task type.

    Raises:
        None.
    """

    info = INFO["chestmnist"]
    data_class = getattr(medmnist, info["python_class"])

    train_transform = transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.25,)),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.25,)),
        ]
    )

    train_dataset = ChestMNISTDatasetWrapper(
        data_class(split="train", transform=train_transform, download=True, root=paths.data_dir)
    )
    val_dataset = ChestMNISTDatasetWrapper(
        data_class(split="val", transform=train_transform, download=True, root=paths.data_dir)
    )
    test_dataset = ChestMNISTDatasetWrapper(
        data_class(split="test", transform=eval_transform, download=True, root=paths.data_dir)
    )

    merged_train_dataset = ConcatDataset([train_dataset, val_dataset])
    return merged_train_dataset, EmptyValidationDataset(), test_dataset, len(info["label"]), "multi_label"


def build_dataset_bundle(
    dataset_name: str,
    cfg: DatasetConfig,
    paths: ProjectPaths,
) -> tuple[Dataset, Dataset, Dataset, int, str]:
    """Build the datasets for one configured task.

    Args:
        dataset_name: Dataset identifier.
        cfg: Dataset configuration.
        paths: Project path configuration.

    Returns:
        Train dataset, validation dataset, test dataset, output dimension, and task type.

    Raises:
        ValueError: If the dataset name is unsupported.
    """

    if dataset_name == "MNIST":
        return build_mnist_or_fashion_bundle(datasets.MNIST, cfg, paths)
    if dataset_name == "Fashion-MNIST":
        return build_mnist_or_fashion_bundle(datasets.FashionMNIST, cfg, paths)
    if dataset_name == "ChestMNIST":
        return build_chestmnist_bundle(cfg, paths)
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def make_dataloaders(
    train_set: Dataset,
    val_set: Dataset,
    test_set: Dataset,
    cfg: DatasetConfig,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create data loaders for train, validation, and test splits.

    Args:
        train_set: Training dataset.
        val_set: Validation dataset.
        test_set: Test dataset.
        cfg: Dataset configuration.

    Returns:
        Train, validation, and test data loaders.

    Raises:
        None.
    """

    common_args = {
        "batch_size": cfg.batch_size,
        "num_workers": 0,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_set, shuffle=True, **common_args)
    val_loader = DataLoader(val_set, shuffle=False, **common_args)
    test_loader = DataLoader(test_set, shuffle=False, **common_args)
    return train_loader, val_loader, test_loader
