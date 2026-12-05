"""ResNet-50 facial expression encoder (ImageNet initialisation, fine-tuned on FER2013)."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

EMBED_DIM = 2048


def build_fer_resnet50(num_classes: int = 7, pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(EMBED_DIM, num_classes))
    return model


def forward_with_embedding(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (2048-d pooled embedding, class logits) in one pass."""
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
    emb = torch.flatten(model.avgpool(x), 1)
    return emb, model.fc(emb)


def load_fer_checkpoint(path, device: str = "cpu") -> nn.Module:
    """Load our own fine-tuned weights (state dict only; weights_only=True, no pickle code)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_fer_resnet50(num_classes=ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()
