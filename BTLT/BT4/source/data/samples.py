from __future__ import annotations

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets, transforms

from source.data.datasets import ChestMNISTDatasetWrapper
from source.settings import DatasetConfig, ProjectPaths

try:
    import medmnist
    from medmnist import INFO
except ImportError as exc:  # pragma: no cover
    raise ImportError("Please install medmnist with: pip install medmnist") from exc


def export_sample_grids(paths: ProjectPaths, configs: dict[str, DatasetConfig]) -> list[str]:
    """Generate sample-grid images for the configured datasets.

    Args:
        paths: Project path configuration.
        configs: Dataset configuration mapping.

    Returns:
        A list of exported PNG file paths as strings.

    Raises:
        None.
    """

    rows, cols = 3, 4
    exported_paths: list[str] = []
    paths.report_img_dir.mkdir(parents=True, exist_ok=True)

    def _save_single_label_grid(
        filename: str,
        title: str,
        dataset_ctor: Callable,
        cfg: DatasetConfig,
    ) -> None:
        """Save a sample grid for a single-label dataset.

        Args:
            filename: Output PNG file name.
            title: Figure title.
            dataset_ctor: Torchvision dataset constructor.
            cfg: Dataset configuration.

        Returns:
            None.

        Raises:
            None.
        """

        transform = transforms.Compose(
            [
                transforms.Resize((cfg.image_size, cfg.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5,), std=(0.5,)),
            ]
        )
        dataset = dataset_ctor(root=paths.data_dir, train=True, download=True, transform=transform)
        figure, axes = plt.subplots(rows, cols, figsize=(6.5, 5))
        for index, axis in enumerate(np.ravel(axes)):
            image, label = dataset[index]
            pixels = (image.squeeze(0) * 0.5 + 0.5).numpy()
            axis.imshow(np.clip(pixels, 0, 1), cmap="gray", vmin=0, vmax=1)
            axis.set_title(int(label), fontsize=7)
            axis.axis("off")
        figure.suptitle(title)
        figure.tight_layout()
        output_path = paths.report_img_dir / filename
        figure.savefig(output_path, dpi=160, bbox_inches="tight")
        plt.close(figure)
        exported_paths.append(str(output_path))

    if "MNIST" in configs:
        _save_single_label_grid(
            filename="report_mnist_grid.png",
            title="MNIST - training samples",
            dataset_ctor=datasets.MNIST,
            cfg=configs["MNIST"],
        )

    if "Fashion-MNIST" in configs:
        _save_single_label_grid(
            filename="report_fashion_mnist_grid.png",
            title="Fashion-MNIST - training samples",
            dataset_ctor=datasets.FashionMNIST,
            cfg=configs["Fashion-MNIST"],
        )

    if "ChestMNIST" in configs:
        cfg = configs["ChestMNIST"]
        transform = transforms.Compose(
            [
                transforms.Resize((cfg.image_size, cfg.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5,), std=(0.25,)),
            ]
        )
        info = INFO["chestmnist"]
        data_class = getattr(medmnist, info["python_class"])
        dataset = ChestMNISTDatasetWrapper(
            data_class(split="train", transform=transform, download=True, root=paths.data_dir)
        )
        figure, axes = plt.subplots(rows, cols, figsize=(6.5, 5))
        for index, axis in enumerate(np.ravel(axes)):
            image, labels = dataset[index]
            pixels = (image.squeeze(0) * 0.25 + 0.5).numpy()
            axis.imshow(np.clip(pixels, 0, 1), cmap="gray", vmin=0, vmax=1)
            axis.set_title(f"+={int(labels.long().sum().item())}", fontsize=7)
            axis.axis("off")
        figure.suptitle("ChestMNIST - training samples")
        figure.tight_layout()
        output_path = paths.report_img_dir / "report_chestmnist_grid.png"
        figure.savefig(output_path, dpi=160, bbox_inches="tight")
        plt.close(figure)
        exported_paths.append(str(output_path))

    return exported_paths
