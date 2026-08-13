"""Speech branch — 4-block CNN over log-mel, BiGRU, attention pooling.

Architecture::

    (1, 128, T) log-mel
      -> 4x [Conv-BN-GELU-Conv-BN-GELU-MaxPool-Dropout]   channels 32/64/128/256
      -> collapse the frequency axis, keep time            (T', 256)
      -> BiGRU(128)                                        (T', 256)
      -> additive attention pooling over time              (256,)
      -> 128-d embedding
      -> 8-class emotion head

The attention pooling is doing double duty. It is the mechanism that turns a
variable-length time sequence into one vector, and its weights are directly the
"which moment of the utterance mattered" explanation that Objective 3 requires
and that the website overlays on the mel-spectrogram. No separate explanation
model is fitted — the weights are read out of the forward pass.

Frequency is pooled in every block; **time is pooled only in the last two**.
That balance is deliberate. Time resolution is what makes the attention weights
interpretable — downsampling time by 16x would give each weight ~190 ms and the
overlay would be too coarse to point at anything. But preserving full time
resolution through all four blocks costs roughly 2 GB of activation memory at
batch 32 and gets the run killed on a modest laptop. Halving time twice leaves
~65 frames over 3 s (~46 ms each), which localises a moment in an utterance
perfectly well, at a quarter of the memory. The choice is exposed as
``speech.model.cnn_time_pool`` in ``config.yaml``.

Expected performance, stated up front
-------------------------------------
8-class accuracy here will be lower than the 90%+ figures common in the RAVDESS
literature, because this split is speaker-independent (actors 22-24 are never
seen in training) while most published splits are random. That is a difference
in evaluation protocol, not in model quality.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SpeechBranch", "AttentionPooling", "ConvBlock"]


class ConvBlock(nn.Module):
    """Two 3x3 convolutions, then pool the frequency axis only."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: int = 3,
        dropout: float = 0.2,
        pool_time: bool = False,
    ):
        super().__init__()
        padding = kernel // 2
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel, padding=padding, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel, padding=padding, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        # Frequency is always halved. Time is halved only in the blocks the
        # config marks — see the module docstring for the memory/resolution
        # trade-off this represents.
        self.pool = nn.MaxPool2d(kernel_size=(2, 2) if pool_time else (2, 1))
        self.dropout = nn.Dropout2d(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.norm1(self.conv1(x)))
        x = F.gelu(self.norm2(self.conv2(x)))
        return self.dropout(self.pool(x))


class AttentionPooling(nn.Module):
    """Additive (Bahdanau-style) attention over the time axis.

    Returns the pooled vector and the per-frame weights. The weights sum to 1
    per sample, which is what lets the website render them as a saliency curve
    aligned to the spectrogram.
    """

    def __init__(self, input_dim: int, attention_dim: int):
        super().__init__()
        self.project = nn.Linear(input_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1, bias=False)

    def forward(
        self, sequence: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        energy = self.score(torch.tanh(self.project(sequence))).squeeze(-1)  # (B, T)
        if mask is not None:
            energy = energy.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(energy, dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), sequence).squeeze(1)
        return pooled, weights


class SpeechBranch(nn.Module):
    """Log-mel -> 8-way emotion logits, with a 128-d embedding for fusion."""

    def __init__(
        self,
        n_mels: int = 128,
        n_classes: int = 8,
        channels: tuple[int, ...] = (32, 64, 128, 256),
        kernel: int = 3,
        conv_dropout: float = 0.2,
        time_pool: tuple[bool, ...] | None = None,
        gru_hidden: int = 128,
        gru_layers: int = 1,
        bidirectional: bool = True,
        attention_dim: int = 128,
        embedding_dim: int = 128,
    ):
        super().__init__()
        self.n_mels = int(n_mels)
        self.n_classes = int(n_classes)
        self.embedding_dim = int(embedding_dim)

        if time_pool is None:
            time_pool = tuple(i >= len(channels) - 2 for i in range(len(channels)))
        if len(time_pool) != len(channels):
            raise ValueError(
                f"speech.model.cnn_time_pool has {len(time_pool)} entries but there are "
                f"{len(channels)} conv blocks; they must match."
            )
        self.time_pool = tuple(bool(t) for t in time_pool)
        self.time_downsample = 2 ** sum(self.time_pool)

        blocks = []
        in_channels = 1
        for out_channels, pool_time in zip(channels, self.time_pool):
            blocks.append(ConvBlock(in_channels, out_channels, kernel, conv_dropout, pool_time))
            in_channels = out_channels
        self.blocks = nn.ModuleList(blocks)

        # Each block halves the frequency axis.
        freq_out = max(self.n_mels // (2 ** len(channels)), 1)
        gru_input = channels[-1] * freq_out

        self.gru = nn.GRU(
            input_size=gru_input,
            hidden_size=int(gru_hidden),
            num_layers=int(gru_layers),
            batch_first=True,
            bidirectional=bool(bidirectional),
            dropout=0.0 if int(gru_layers) == 1 else 0.2,
        )
        gru_output = int(gru_hidden) * (2 if bidirectional else 1)

        self.attention = AttentionPooling(gru_output, int(attention_dim))
        self.embed = nn.Sequential(
            nn.Linear(gru_output, self.embedding_dim),
            nn.BatchNorm1d(self.embedding_dim),
            nn.GELU(),
        )
        self.head = nn.Linear(self.embedding_dim, self.n_classes)

    def features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the embedding and the per-frame attention weights."""
        if x.ndim == 3:  # (B, n_mels, T) -> add the channel axis
            x = x.unsqueeze(1)
        for block in self.blocks:
            x = block(x)
        # (B, C, F', T) -> (B, T, C*F')
        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).reshape(b, t, c * f)
        sequence, _ = self.gru(x)
        pooled, weights = self.attention(sequence)
        return self.embed(pooled), weights

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        embedding, weights = self.features(x)
        logits = self.head(embedding)
        return (logits, weights) if return_attention else logits

    @torch.no_grad()
    def embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Frozen-branch embedding extraction for the fusion stage."""
        self.eval()
        return self.features(x)[0]
