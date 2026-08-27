from __future__ import annotations

import torch
from torch import nn


class LeNet5(nn.Module):
    """Implement the LeNet-5 architecture used in the experiments.

    Args:
        num_classes: Output dimension of the classifier head.

    Returns:
        None.

    Raises:
        None.
    """

    def __init__(self, num_classes: int) -> None:
        """Initialize model layers.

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

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run a forward pass.

        Args:
            inputs: Input image batch.

        Returns:
            Model logits.

        Raises:
            None.
        """

        return self.classifier(self.features(inputs))


def build_model(output_dim: int, device: torch.device) -> nn.Module:
    """Create a LeNet-5 model on the requested device.

    Args:
        output_dim: Number of output classes.
        device: Target device.

    Returns:
        A LeNet-5 model on the target device.

    Raises:
        None.
    """

    return LeNet5(num_classes=output_dim).to(device)
