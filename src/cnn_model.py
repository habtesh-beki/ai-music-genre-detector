"""Model B: a compact CNN over log-Mel spectrograms.

Each convolution slides small filters over the time-frequency picture. Early
layers respond to edges (a drum hit is a vertical line, a held note a
horizontal one); deeper layers combine them into rhythm and timbre patterns.
"""
import torch
from torch import nn


def block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class GenreCNN(nn.Module):
    def __init__(self, n_classes: int = 10, channels=(16, 32, 64, 128),
                 dropout: float = 0.3):
        super().__init__()
        self.config = {"n_classes": n_classes, "channels": list(channels), "dropout": dropout}
        widths = [1, *channels]
        self.features = nn.Sequential(
            *[block(a, b) for a, b in zip(widths[:-1], widths[1:])])
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(channels[-1] * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        # average over frequency, then both mean and max over time
        x = x.mean(dim=2)
        return torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns logits; softmax is applied in the loss and at inference."""
        return self.head(self.embed(x))


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = GenreCNN(**ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
