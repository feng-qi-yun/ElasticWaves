"""Neural network architectures for 1D phononic crystal forward surrogate & inverse design.

Includes:
1. ForwardMLP: Baseline fully-connected network (ignores spatial periodicity).
2. ForwardCNN1D: 1D Residual CNN with either 'zeros' or 'circular' padding.
   - Circular padding + global average/max pooling enforces exact Bloch cyclic
     shift invariance by construction!
3. DirectInverseNet: Maps target attenuation spectrum directly to M binary logits
   (baseline showing one-to-many degeneracy collapse).
4. TandemGenerator: Maps target attenuation spectrum -> continuous/STE-binarized
   M-sublayer unit cell -> frozen ForwardCNN1D surrogate -> predicted spectrum.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ForwardMLP(nn.Module):
    def __init__(self, seq_len: int = 20, out_dim: int = 128, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(seq_len, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, M)
        return F.softplus(self.net(x), beta=5.0)


class ResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, padding_mode: str = "circular"):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size, padding=pad, padding_mode=padding_mode
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size, padding=pad, padding_mode=padding_mode
        )
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(x + h)


class ForwardCNN1D(nn.Module):
    """Physics-informed 1D ResNet with optional circular padding for Bloch periodicity.

    When padding_mode='circular' and global_pool=True, the network is
    mathematically invariant to any cyclic shift of the unit cell!
    Also supports dihedral (mirror reversal) symmetrization by averaging
    representations of x and flip(x).
    """

    def __init__(
        self,
        out_dim: int = 128,
        channels: int = 96,
        padding_mode: str = "circular",
        dihedral_sym: bool = True,
    ):
        super().__init__()
        self.padding_mode = padding_mode
        self.dihedral_sym = dihedral_sym
        self.stem = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=5, padding=2, padding_mode=padding_mode),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            ResBlock1D(channels, kernel_size=5, padding_mode=padding_mode),
            ResBlock1D(channels, kernel_size=5, padding_mode=padding_mode),
            ResBlock1D(channels, kernel_size=3, padding_mode=padding_mode),
            ResBlock1D(channels, kernel_size=3, padding_mode=padding_mode),
        )
        self.head = nn.Sequential(
            nn.Linear(channels * 2, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, out_dim),
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.unsqueeze(1))  # (B, C, M)
        h = self.blocks(h)
        h_mean = h.mean(dim=-1)
        h_max = h.max(dim=-1).values
        return torch.cat([h_mean, h_max], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dihedral_sym:
            feat = 0.5 * (self._encode(x) + self._encode(torch.flip(x, dims=[-1])))
        else:
            feat = self._encode(x)
        return F.softplus(self.head(feat), beta=5.0)


class InverseGenerator(nn.Module):
    """Maps a 128-point target attenuation spectrum to M=20 material probabilities."""

    def __init__(self, in_dim: int = 128, seq_len: int = 20, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, seq_len),
        )

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        return self.net(spec)  # logits of shape (B, M)


def straight_through_binarize(logits: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    """Straight-Through Estimator (STE) binarization for discrete {0, 1} unit cells."""
    probs = torch.sigmoid(logits / temp)
    hard = (probs >= 0.5).float()
    return hard + (probs - probs.detach())
