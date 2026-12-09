"""The two course-level temporal classifiers and their shared data loader."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset


class PrefixDataset(Dataset):
    """Causal prefix examples; each input ends at prefix_length - 1."""

    def __init__(
        self,
        encoded: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        samples: list[tuple[str, int]],
        context: int,
        feature_variant: str = "full",
    ) -> None:
        self.encoded = encoded
        self.samples = samples
        self.context = context
        self.feature_variant = feature_variant

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, int]:
        sequence_id, prefix_length = self.samples[index]
        cats, nums, labels = self.encoded[sequence_id]
        start = max(0, prefix_length - self.context)
        categorical = torch.from_numpy(cats[start:prefix_length])
        numeric = torch.from_numpy(nums[start:prefix_length])
        if self.feature_variant != "full":
            numeric = numeric.clone()
            if self.feature_variant in {"remove_numeric", "remove_numeric_and_time", "remove_numeric_and_time_event", "remove_numeric_and_time_metadata"}:
                numeric[:, :32] = 0
            if self.feature_variant in {"remove_time_gap", "remove_numeric_and_time", "remove_numeric_and_time_event", "remove_numeric_and_time_metadata"}:
                numeric[:, -2] = 0
            if self.feature_variant.endswith("_event"):
                categorical = categorical.clone()
                categorical[:, 0] = 0
            if self.feature_variant.endswith("_metadata"):
                categorical = categorical.clone()
                categorical[:, 1:] = 0
            if self.feature_variant not in {"remove_numeric", "remove_time_gap", "remove_numeric_and_time", "remove_numeric_and_time_event", "remove_numeric_and_time_metadata"}:
                raise ValueError(f"Unknown feature variant {self.feature_variant}.")
        return categorical, numeric, int(labels[prefix_length]) if prefix_length < len(labels) else 0


def collate_prefixes(batch: list[tuple[Tensor, Tensor, int]]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Right-pad inputs: categories [B,T,7], numbers [B,T,34], lengths [B]."""
    lengths = torch.tensor([len(cats) for cats, _, _ in batch], dtype=torch.long)
    max_length = int(lengths.max())
    categorical = torch.zeros((len(batch), max_length, batch[0][0].shape[1]), dtype=torch.long)
    numeric = torch.zeros((len(batch), max_length, batch[0][1].shape[1]), dtype=torch.float32)
    targets = torch.tensor([target for _, _, target in batch], dtype=torch.long)
    for row, (cats, nums, _) in enumerate(batch):
        categorical[row, : len(cats)] = cats
        numeric[row, : len(nums)] = nums
    return categorical, numeric, lengths, targets


class InputEncoder(nn.Module):
    """Embeds categorical measurements and projects numerical measurements."""

    def __init__(self, cardinalities: list[int], numeric_dim: int, embedding_dim: int = 12) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(size, embedding_dim, padding_idx=0) for size in cardinalities]
        )
        self.numeric = nn.Sequential(nn.Linear(numeric_dim, embedding_dim), nn.ReLU())
        self.output_dim = embedding_dim * (len(cardinalities) + 1)

    def forward(self, categorical: Tensor, numeric: Tensor) -> Tensor:
        embeddings = [layer(categorical[..., column]) for column, layer in enumerate(self.embeddings)]
        embeddings.append(self.numeric(numeric))
        return torch.cat(embeddings, dim=-1)


class GRUClassifier(nn.Module):
    """GRU next-event model over the last causal context window."""

    def __init__(
        self, cardinalities: list[int], numeric_dim: int, classes: int, hidden_size: int = 96, dropout: float = 0.15
    ) -> None:
        super().__init__()
        self.input_encoder = InputEncoder(cardinalities, numeric_dim)
        self.gru = nn.GRU(self.input_encoder.output_dim, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, classes))

    def forward(self, categorical: Tensor, numeric: Tensor, lengths: Tensor) -> Tensor:
        encoded = self.input_encoder(categorical, numeric)
        packed = pack_padded_sequence(encoded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.head(hidden[-1])


class TransformerClassifier(nn.Module):
    """Masked self-attention classifier over the same causal context window."""

    def __init__(
        self,
        cardinalities: list[int],
        numeric_dim: int,
        classes: int,
        context: int,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_encoder = InputEncoder(cardinalities, numeric_dim)
        hidden_size = self.input_encoder.output_dim
        self.position = nn.Embedding(context, hidden_size)
        block = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=heads,
            dim_feedforward=hidden_size * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(block, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Dropout(dropout), nn.Linear(hidden_size, classes))

    def forward(self, categorical: Tensor, numeric: Tensor, lengths: Tensor) -> Tensor:
        batch, steps, _ = categorical.shape
        positions = torch.arange(steps, device=categorical.device).unsqueeze(0).expand(batch, -1)
        encoded = self.input_encoder(categorical, numeric) + self.position(positions)
        causal_mask = torch.triu(torch.ones((steps, steps), dtype=torch.bool, device=categorical.device), diagonal=1)
        padding_mask = torch.arange(steps, device=categorical.device).unsqueeze(0) >= lengths.unsqueeze(1)
        hidden = self.encoder(encoded, mask=causal_mask, src_key_padding_mask=padding_mask)
        final_state = hidden[torch.arange(batch, device=hidden.device), lengths - 1]
        return self.head(final_state)
