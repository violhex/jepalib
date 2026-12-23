"""Attentive classification on frozen tokens.

Mean pooling hides information that sits in only a few tokens. This probe learns which tokens to
read: one trained query attends to all of them, and a small MLP classifies the result, as described
in the V-JEPA paper (https://arxiv.org/abs/2404.08471). The encoder stays frozen.
"""

import logging
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from jepalib.evaluation.features import hold_out
from jepalib.training.schedules import learning_rate_at

logger = logging.getLogger(__name__)

LEARNING_RATES = (3e-4, 1e-3, 3e-3)
CHUNK_SIZE = 1024


@dataclass(frozen=True, slots=True, kw_only=True)
class AttentiveProbeConfig:
    """Training of an attentive probe. The command line turns every field into a flag."""

    probe_lr: float | None = field(
        default=None,
        metadata={"help": "Peak LR of the probe, by default the best on held-out training data"},
    )
    probe_epochs: int = field(default=20, metadata={"help": "Epochs of attentive probe training"})
    probe_batch_size: int = field(
        default=256, metadata={"help": "Samples per step of the attentive probe"}
    )
    probe_weight_decay: float = field(
        default=0.01, metadata={"help": "Weight decay of the attentive probe"}
    )
    probe_seed: int = field(default=0, metadata={"help": "Seed of the attentive probe"})

    def __post_init__(self) -> None:
        """Validate the optimization settings."""
        if self.probe_lr is not None and self.probe_lr <= 0:
            raise ValueError(f"probe_lr must be positive, got {self.probe_lr}")
        if min(self.probe_epochs, self.probe_batch_size) < 1:
            raise ValueError("probe_epochs and probe_batch_size must be positive")
        if self.probe_weight_decay < 0:
            raise ValueError(
                f"probe_weight_decay must not be negative, got {self.probe_weight_decay}"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class AttentiveProbeResult:
    """Accuracy of an attentive probe.

    Attributes:
        top1: Fraction of samples whose best class is correct.
        top5: Fraction of samples with the correct class among the best five.
        learning_rate: Peak learning rate of the probe.
    """

    top1: float
    top5: float
    learning_rate: float


class AttentiveProbe(nn.Module):
    """Classifier that reads a token sequence through one learned query.

    Attributes:
        mean: Mean of the training tokens with shape (D,).
        std: Standard deviation of the training tokens with shape (D,).
    """

    mean: Tensor
    std: Tensor

    def __init__(self, embed_dim: int, num_classes: int, *, mean: Tensor, std: Tensor) -> None:
        """Initialize the query, attention, MLP, and classifier.

        Args:
            embed_dim: Dimension of the tokens.
            num_classes: Number of classes.
            mean: Mean of the training tokens with shape (D,).
            std: Standard deviation of the training tokens with shape (D,).
        """
        super().__init__()
        self.num_heads = embed_dim // 64 if embed_dim % 64 == 0 else 1
        self.query = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.to_query = nn.Linear(embed_dim, embed_dim)
        self.to_key_value = nn.Linear(embed_dim, 2 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

        nn.init.trunc_normal_(self.query, std=0.02)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens: Tensor) -> Tensor:
        """Classify token sequences.

        Args:
            tokens: Frozen tokens with shape (B, N, D).

        Returns:
            Class logits with shape (B, C).
        """
        inputs = (tokens - self.mean) / self.std
        query = self.query.expand(len(inputs), -1, -1)
        key, value = self.to_key_value(inputs).chunk(2, dim=-1)
        attended = F.scaled_dot_product_attention(
            self._split_heads(self.to_query(query)),
            self._split_heads(key),
            self._split_heads(value),
        )
        pooled = query + self.proj(attended.transpose(1, 2).flatten(2))
        pooled = pooled + self.mlp(pooled)
        return self.head(self.norm(pooled.squeeze(1)))

    def _split_heads(self, tokens: Tensor) -> Tensor:
        """Split tokens into attention heads.

        Args:
            tokens: Tokens with shape (B, N, D).

        Returns:
            Tokens with shape (B, H, N, D / H).
        """
        return tokens.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)

    @torch.no_grad()
    def predict(self, tokens: Tensor) -> Tensor:
        """Rank the most likely classes.

        Args:
            tokens: Frozen tokens with shape (M, N, D), on any device and in any precision.

        Returns:
            Up to five classes per sample with shape (M, min(5, C)), best first, on the CPU.
        """
        num_ranked = min(5, self.head.out_features)
        return torch.cat(
            [
                self(chunk.to(self.mean.device).float()).topk(num_ranked, dim=1).indices.cpu()
                for chunk in tokens.split(CHUNK_SIZE)
            ]
        )


def fit_attentive_probe(
    tokens: Tensor,
    labels: Tensor,
    *,
    num_classes: int,
    learning_rate: float,
    config: AttentiveProbeConfig | None = None,
    subset: Tensor | None = None,
    device: torch.device | str = "cpu",
) -> AttentiveProbe:
    """Train an attentive probe with AdamW, a short warmup, and cosine decay.

    The global random state is left as it was.

    Args:
        tokens: Frozen training tokens with shape (M, N, D), in any precision.
        labels: Classes with shape (M,).
        num_classes: Number of classes.
        learning_rate: Peak learning rate.
        config: Training of the probe, or None for the defaults.
        subset: Indices of the samples to train on, or None for all. The tokens can take gigabytes,
            so this avoids a copy.
        device: Device that trains the probe.

    Returns:
        The trained probe.
    """
    config = config if config is not None else AttentiveProbeConfig()
    subset = subset if subset is not None else torch.arange(len(tokens))
    mean, std = _token_statistics(tokens, subset)
    with torch.random.fork_rng():
        torch.manual_seed(config.probe_seed)
        probe = AttentiveProbe(tokens.shape[-1], num_classes, mean=mean, std=std).to(device)

    optimizer = torch.optim.AdamW(
        probe.parameters(), lr=learning_rate, weight_decay=config.probe_weight_decay
    )
    order = torch.Generator().manual_seed(config.probe_seed)
    steps_per_epoch = math.ceil(len(subset) / config.probe_batch_size)
    total_steps = steps_per_epoch * config.probe_epochs
    step = 0

    with torch.enable_grad():
        for _ in range(config.probe_epochs):
            shuffled = subset[torch.randperm(len(subset), generator=order)]
            for indices in shuffled.split(config.probe_batch_size):
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate_at(
                        step,
                        warmup_steps=total_steps // 20,
                        total_steps=total_steps,
                        start_lr=0.1 * learning_rate,
                        peak_lr=learning_rate,
                        final_lr=0.0,
                    )
                logits = probe(tokens[indices].to(device).float())
                loss = F.cross_entropy(logits, labels[indices].to(device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                step += 1
    return probe.eval()


def score_attentive(
    train_tokens: Tensor,
    train_labels: Tensor,
    val_tokens: Tensor,
    val_labels: Tensor,
    config: AttentiveProbeConfig | None = None,
    device: torch.device | str = "cpu",
) -> AttentiveProbeResult:
    """Train an attentive probe and classify the validation samples.

    Without a fixed learning rate, held-out training samples choose one, and the final probe is
    trained on all of them. The validation labels only score the final probe.

    Args:
        train_tokens: Labelled tokens with shape (M, N, D).
        train_labels: Classes with shape (M,).
        val_tokens: Tokens to classify with shape (K, N, D).
        val_labels: Correct classes with shape (K,).
        config: Training of the probe, or None for the defaults.
        device: Device that trains the probe.

    Returns:
        The accuracy.

    Raises:
        ValueError: If no class has enough training samples to hold any out.
    """
    config = config if config is not None else AttentiveProbeConfig()
    num_classes = int(train_labels.max().item()) + 1
    learning_rate = config.probe_lr
    if learning_rate is None:
        learning_rate = _choose_learning_rate(
            train_tokens, train_labels, num_classes, config, device
        )

    probe = fit_attentive_probe(
        train_tokens,
        train_labels,
        num_classes=num_classes,
        learning_rate=learning_rate,
        config=config,
        device=device,
    )
    correct = probe.predict(val_tokens) == val_labels[:, None]
    return AttentiveProbeResult(
        top1=correct[:, 0].float().mean().item(),
        top5=correct.any(dim=1).float().mean().item(),
        learning_rate=learning_rate,
    )


def _choose_learning_rate(
    tokens: Tensor,
    labels: Tensor,
    num_classes: int,
    config: AttentiveProbeConfig,
    device: torch.device | str,
) -> float:
    """Find the learning rate with the best accuracy on held-out training samples.

    Args:
        tokens: Training tokens with shape (M, N, D).
        labels: Classes with shape (M,).
        num_classes: Number of classes.
        config: Training of the probe.
        device: Device that trains the probes.

    Returns:
        The best of LEARNING_RATES, and the smallest one if several are equally good.
    """
    held_out = hold_out(labels)
    kept = torch.nonzero(~held_out).squeeze(1)
    best_rate, best_accuracy = LEARNING_RATES[0], -1.0
    for rate in LEARNING_RATES:
        probe = fit_attentive_probe(
            tokens,
            labels,
            num_classes=num_classes,
            learning_rate=rate,
            config=config,
            subset=kept,
            device=device,
        )
        correct = probe.predict(tokens[held_out])[:, 0] == labels[held_out]
        accuracy = correct.float().mean().item()
        logger.debug("attentive probe lr=%g held-out top1=%.4f", rate, accuracy)
        if accuracy > best_accuracy:
            best_rate, best_accuracy = rate, accuracy
    return best_rate


def _token_statistics(tokens: Tensor, subset: Tensor) -> tuple[Tensor, Tensor]:
    """Measure the mean and standard deviation of every token dimension.

    Args:
        tokens: Tokens with shape (M, N, D), in any precision.
        subset: Indices of the samples to measure.

    Returns:
        The mean and the standard deviation with shape (D,), in single precision.
    """
    count = len(subset) * tokens.shape[1]
    total = torch.zeros(tokens.shape[-1], dtype=torch.float64, device=tokens.device)
    squares = torch.zeros_like(total)
    for indices in subset.split(CHUNK_SIZE):
        values = tokens[indices].flatten(0, 1).double()
        total += values.sum(0)
        squares += values.square().sum(0)
    mean = total / count
    variance = (squares / count - mean.square()).clamp(min=0)
    return mean.float(), variance.sqrt().clamp(min=1e-6).float()
