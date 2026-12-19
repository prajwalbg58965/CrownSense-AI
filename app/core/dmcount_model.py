"""
Minimal DM-Count VGG19 density estimation network definition.

Paper:
    Boyu Wang, Huidong Liu, Dimitris Samaras, Minh Hoai,
    "Distribution Matching for Crowd Counting", NeurIPS 2020.

Source repository:
    https://github.com/cvlab-stonybrook/DM-Count (models.py)
"""
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

_CFG_E: list[int | str] = [
    64, 64, "M",
    128, 128, "M",
    256, 256, 256, 256, "M",
    512, 512, 512, 512, "M",
    512, 512, 512, 512,
]


def make_layers(cfg: list[int | str], batch_norm: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    in_channels = 3
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            out_ch = int(v)
            conv2d = nn.Conv2d(in_channels, out_ch, kernel_size=3, padding=1)
            if batch_norm:
                layers.extend([conv2d, nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)])
            else:
                layers.extend([conv2d, nn.ReLU(inplace=True)])
            in_channels = out_ch
    return nn.Sequential(*layers)


class VGG(nn.Module):
    """DM-Count VGG19 regression backbone predicting a 1/8-scale density map."""

    def __init__(self, features: nn.Sequential) -> None:
        super().__init__()
        self.features = features
        self.reg_layer = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.density_layer = nn.Sequential(nn.Conv2d(128, 1, 1), nn.ReLU())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.features(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.reg_layer(x)
        mu = self.density_layer(x)
        b, _, _, _ = mu.size()
        mu_sum = mu.view([b, -1]).sum(1).unsqueeze(1).unsqueeze(2).unsqueeze(3)
        mu_normed = mu / (mu_sum + 1e-6)
        return mu, mu_normed


def vgg19(weights_path: str | Path | None = None, device: torch.device | None = None) -> VGG:
    """Build DM-Count VGG19 model and optionally load checkpoint weights."""
    model = VGG(make_layers(_CFG_E))
    if weights_path is not None:
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"DM-Count weights not found: {path}")
        map_loc = device if device is not None else torch.device("cpu")
        ckpt = torch.load(path, map_location=map_loc, weights_only=True)
        if isinstance(ckpt, dict):
            state = ckpt.get("state_dict") or ckpt.get("model") or ckpt
        else:
            state = ckpt
        cleaned = {k.removeprefix("module."): v for k, v in state.items()}
        model.load_state_dict(cleaned, strict=True)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model
