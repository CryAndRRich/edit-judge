import math

import torch
import torch.nn.functional as functional
from torch import nn

LOSSES = ("bt", "soft", "uncertainty")
HEADS = ("linear", "mlp")


class ScoreHead(nn.Module):

    def __init__(self, n_inputs: int, head: str = "mlp", hidden: int = 64, dropout: float = 0.3,
                 input_dropout: float = 0.1, uncertainty: bool = False):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"unknown head {head!r}; expected one of {HEADS}")
        outputs = 2 if uncertainty else 1
        self.uncertainty = uncertainty
        layers = [nn.Dropout(input_dropout)]
        if head == "linear":
            layers.append(nn.Linear(n_inputs, outputs))
        else:
            layers += [nn.Linear(n_inputs, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, outputs)]
        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        output = self.net(features)
        return output[:, 0], (output[:, 1] if self.uncertainty else None)


def pair_loss(mu_a, mu_b, logvar_a, logvar_b, target: torch.Tensor, loss: str) -> torch.Tensor:
    if loss in ("bt", "soft"):
        return functional.binary_cross_entropy_with_logits(mu_a - mu_b, target)
    if loss == "uncertainty":
        standardised = (mu_a - mu_b) / torch.sqrt(logvar_a.exp() + logvar_b.exp() + 1e-6)
        probability = (0.5 * (1 + torch.erf(standardised / math.sqrt(2)))).clamp(1e-6, 1 - 1e-6)
        return functional.binary_cross_entropy(probability, target)
    raise ValueError(f"unknown loss {loss!r}; expected one of {LOSSES}")
