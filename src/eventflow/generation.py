"""Event-only GRU rollouts and held-out sequence diagnostics.

Run: PYTHONPATH=src python -m eventflow.generation --data-dir data
This analysis never opens the test-label file or uses test prefixes. Its
training and evaluation systems are separated before any statistics are fit.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import jensenshannon
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class EventGRU(nn.Module):
    """Predict the next event at each position from earlier event identities."""

    def __init__(self, classes: int, embedding: int = 24, hidden: int = 64) -> None:
        super().__init__()
        self.embedding = nn.Embedding(classes, embedding)
        self.gru = nn.GRU(embedding, hidden, batch_first=True)
        self.head = nn.Linear(hidden, classes)

    def forward(self, inputs: torch.Tensor, hidden: torch.Tensor | None = None):
        # inputs [batch, time]; logits [batch, time, class].
        output, hidden = self.gru(self.embedding(inputs), hidden)
        return self.head(output), hidden


def make_windows(sequences: list[np.ndarray], context: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Use nonoverlapping windows, each target shifted by one event."""
    inputs = []
    targets = []
    for sequence in sequences:
        for start in range(0, len(sequence) - context, context):
            inputs.append(sequence[start : start + context])
            targets.append(sequence[start + 1 : start + context + 1])
    return torch.tensor(np.asarray(inputs), dtype=torch.long), torch.tensor(np.asarray(targets), dtype=torch.long)


def fit_model(sequences: list[np.ndarray], classes: int, epochs: int, batch_size: int, seed: int):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    inputs, targets = make_windows(sequences, context=32)
    model = EventGRU(classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=batch_size, shuffle=True, num_workers=0)
    losses = []
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        count = 0
        for x, y in loader:
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = nn.functional.cross_entropy(logits.reshape(-1, classes), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * x.numel()
            count += x.numel()
        losses.append(loss_sum / count)
        print(f"generation epoch {epoch + 1}/{epochs}: train loss {losses[-1]:.4f}", flush=True)
    return model, losses


def sample_gru(model: EventGRU, prefixes: np.ndarray, length: int, seed: int) -> np.ndarray:
    """Sample from the predicted categorical distribution at every step."""
    torch.manual_seed(seed)
    model.eval()
    result = []
    with torch.no_grad():
        logits, hidden = model(torch.as_tensor(prefixes, dtype=torch.long))
        for _ in range(length):
            sampled = torch.multinomial(torch.softmax(logits[:, -1, :], dim=-1), num_samples=1)
            result.append(sampled[:, 0].numpy())
            logits, hidden = model(sampled, hidden)
    return np.stack(result, axis=1)


def sample_reference(prefixes: np.ndarray, transition: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    """First-order Markov reference estimated only from training events."""
    last = prefixes[:, -1].copy()
    output = np.empty((len(prefixes), length), dtype=np.int64)
    for step in range(length):
        draws = rng.random(len(last))
        last = (draws[:, None] > np.cumsum(transition[last], axis=1)).sum(axis=1)
        output[:, step] = last
    return output


def ngram_counts(sequences: np.ndarray, n: int, classes: int) -> np.ndarray:
    counts = np.zeros(classes**n, dtype=np.int64)
    for position in range(sequences.shape[1] - n + 1):
        index = np.zeros(len(sequences), dtype=np.int64)
        for offset in range(n):
            index = index * classes + sequences[:, position + offset]
        np.add.at(counts, index, 1)
    return counts


def js_divergence(left: np.ndarray, right: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits (zero means identical distributions)."""
    return float(jensenshannon(left, right, base=2.0) ** 2)


def diagnostics(samples: np.ndarray, real: np.ndarray, train_ngrams: set[tuple[int, ...]], classes: int) -> dict[str, float]:
    unigrams = ngram_counts(samples, 1, classes)
    bigrams = ngram_counts(samples, 2, classes)
    trigrams = ngram_counts(samples, 3, classes)
    generated_ngrams = [tuple(row[start : start + 5]) for row in samples for start in range(samples.shape[1] - 4)]
    unique_sequences = len({tuple(row) for row in samples}) / len(samples)
    return {
        "unigram_js_bits": js_divergence(unigrams, ngram_counts(real, 1, classes)),
        "bigram_js_bits": js_divergence(bigrams, ngram_counts(real, 2, classes)),
        "unique_trigram_fraction": float(np.count_nonzero(trigrams) / trigrams.sum()),
        "unique_sequence_fraction": float(unique_sequences),
        "training_fivegram_match_fraction": float(np.mean([gram in train_ngrams for gram in generated_ngrams])),
    }


def run(data_dir: Path, output_dir: Path, epochs: int = 5, seed: int = 2210) -> dict[str, object]:
    started = time.monotonic()
    rng = np.random.default_rng(seed)
    frame = pd.read_csv(data_dir / "eventflow_train.csv", usecols=["sequence_id", "event_index", "event_type"])
    frame = frame.sort_values(["sequence_id", "event_index"])
    raw_sequences = [group["event_type"].to_numpy() for _, group in frame.groupby("sequence_id", sort=True)]
    order = rng.permutation(len(raw_sequences))
    heldout_count = len(raw_sequences) // 5
    raw_training = [raw_sequences[index] for index in order[heldout_count:]]
    raw_heldout = [raw_sequences[index] for index in order[:heldout_count]]
    classes = sorted(set(np.concatenate(raw_training)))
    lookup = {name: index for index, name in enumerate(classes)}
    training = [np.asarray([lookup[name] for name in sequence], dtype=np.int64) for sequence in raw_training]
    heldout = [np.asarray([lookup[name] for name in sequence], dtype=np.int64) for sequence in raw_heldout]
    # Prefix length 90 leaves a 20-event real continuation for every system.
    # Use disjoint held-out systems for rollouts, real targets and real reference.
    prefix_count, copies, prefix_length, rollout_length = 100, 4, 90, 20
    rollout_prefixes = np.repeat(np.stack([s[:prefix_length] for s in heldout[:prefix_count]]), copies, axis=0)
    # Match the number of independent systems in every comparison. Real systems
    # have only one observed future per prefix, so their future is repeated.
    target_real = np.repeat(
        np.stack([s[prefix_length : prefix_length + rollout_length] for s in heldout[prefix_count : 2 * prefix_count]]),
        copies,
        axis=0,
    )
    real_reference = np.repeat(
        np.stack([s[prefix_length : prefix_length + rollout_length] for s in heldout[2 * prefix_count : 3 * prefix_count]]),
        copies,
        axis=0,
    )

    model, losses = fit_model(training, len(classes), epochs, batch_size=256, seed=seed)
    generated = sample_gru(model, rollout_prefixes, rollout_length, seed + 1)
    counts = np.full((len(classes), len(classes)), 0.25)
    for sequence in training:
        np.add.at(counts, (sequence[:-1], sequence[1:]), 1)
    transition = counts / counts.sum(axis=1, keepdims=True)
    markov = sample_reference(rollout_prefixes, transition, rollout_length, rng)
    marginal = np.bincount(np.concatenate(training), minlength=len(classes)).astype(float)
    marginal /= marginal.sum()
    independent = rng.choice(len(classes), size=generated.shape, p=marginal)
    train_ngrams = {tuple(s[start : start + 5]) for s in training for start in range(len(s) - 4)}
    outputs = {
        "event_gru": diagnostics(generated, target_real, train_ngrams, len(classes)),
        "markov_reference": diagnostics(markov, target_real, train_ngrams, len(classes)),
        "independent_reference": diagnostics(independent, target_real, train_ngrams, len(classes)),
        "real_vs_real": diagnostics(real_reference, target_real, train_ngrams, len(classes)),
    }
    decode = lambda sequence: [classes[index] for index in sequence]
    examples = [
        {
            "heldout_prefix_tail": decode(rollout_prefixes[copy][-8:]),
            "generated": decode(generated[copy]),
            "real_continuation_same_prefix": decode(heldout[0][prefix_length : prefix_length + rollout_length]),
        }
        for copy in range(copies)
    ]
    result = {
        "run_id": f"GEN-event-gru-seed{seed}",
        "description": "Event-only GRU trained from scratch; autoregressive categorical sampling.",
        "seed": seed,
        "train_systems": len(training),
        "heldout_systems": len(heldout),
        "prefixes": prefix_count,
        "rollouts_per_prefix": copies,
        "rollout_length": rollout_length,
        "prefix_length": prefix_length,
        "training_epochs": epochs,
        "training_loss": losses,
        "diagnostics": outputs,
        "examples": examples,
        "seconds": round(time.monotonic() - started, 1),
        "limitations": "Single held-out split; fixed prefix and rollout length; no significance claim. Real futures are repeated four times to match the 100 independent generated prefixes, making real unique-sequence fractions 25% by design and not comparable as diversity measures. Five-gram matches do not establish copying.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "generation.json").write_text(json.dumps(result, indent=2) + "\n")
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    names = ["Event GRU", "Markov", "Independent", "Real vs real"]
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for axis, metric, title in zip(
        axes,
        ["unigram_js_bits", "bigram_js_bits"],
        ["Event frequencies", "Event ordering (bigrams)"],
    ):
        axis.bar(names, [value[metric] for value in outputs.values()], color=["#2563eb", "#64748b", "#94a3b8", "#10b981"])
        axis.set(title=title, ylabel="Jensen-Shannon divergence (bits) ↓")
        axis.tick_params(axis="x", rotation=25)
    figure.tight_layout()
    figure.savefig(figure_dir / "generation_diagnostics.png", dpi=180)
    plt.close(figure)
    print(json.dumps(result["diagnostics"], indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2210)
    arguments = parser.parse_args()
    run(arguments.data_dir, arguments.output_dir, arguments.epochs, arguments.seed)
