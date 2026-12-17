"""Cross-character supervision for the pooled style vector used by adaptive fusion."""

import torch
from torch import nn
from torch.nn import functional as F


class StyleContrastiveLoss(nn.Module):
    """Symmetric in-batch contrast. Same-font pairs are never negatives."""

    def __init__(self, temperature=0.07):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(self, reference, target, labels, valid):
        if reference.shape != target.shape or reference.ndim != 2:
            raise ValueError("expected matching [batch, channels] embeddings")
        keep = valid.to(reference.device, dtype=torch.bool)
        ids = labels.to(reference.device)[keep]
        if ids.numel() < 2 or ids.unique().numel() < 2:
            return reference.float().sum() * 0
        with torch.autocast(device_type=reference.device.type, enabled=False):
            x = F.normalize(reference[keep].float(), dim=1)
            y = F.normalize(target[keep].float(), dim=1)
            logits = x @ y.T / self.temperature
            positives = (ids[:, None] == ids[None, :]).float()
            weights = positives / positives.sum(1, keepdim=True)
            return (F.cross_entropy(logits, weights) + F.cross_entropy(logits.T, weights)) / 2
