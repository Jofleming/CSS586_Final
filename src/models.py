from __future__ import annotations
import torch.nn as nn
from torchvision.models import (
    resnet18,
    resnet34,
    resnet50,
    ResNet18_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
)


def build_resnet_encoder(name="resnet18", pretrained=False):
    name = name.lower()

    if name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        feat_dim = model.fc.in_features
    elif name == "resnet34":
        model = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        feat_dim = model.fc.in_features
    elif name == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        feat_dim = model.fc.in_features
    else:
        raise ValueError(f"Unsupported encoder: {name}")

    model.fc = nn.Identity()
    return model, feat_dim


class ProjectionHead(nn.Module):
    def __init__(self, in_dim, hidden_dim=512, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class SimCLRModel(nn.Module):
    def __init__(self, encoder, feat_dim, proj_hidden=512, proj_out=128):
        super().__init__()
        self.encoder = encoder
        self.projector = ProjectionHead(feat_dim, proj_hidden, proj_out)

    def forward(self, x):
        h = self.encoder(x)
        z = self.projector(h)
        return h, z


class BinaryClassifier(nn.Module):
    def __init__(self, encoder, feat_dim, dropout=0.3):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 1),
        )

    def forward(self, x):
        feats = self.encoder(x)
        logits = self.head(feats).squeeze(1)
        return logits