"""Validated, serializable training configuration."""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 10  # Total number of training steps to run
    world_size: int = 2  # Number of distributed workers (ranks) to use
    batch_size: int = 4  # Number of samples per rank per step
    sequence_length: int = 16  # Length of each input sequence
    vocab_size: int = 64  # Size of the vocabulary for input sequences
    d_model: int = 32  # Dimensionality of the model's hidden representations
    nhead: int = 4  # Number of attention heads in the model
    layers: int = 1  # Number of layers in the model
    learning_rate: float = 0.001  # Learning rate for the optimizer
    seed: int = 42  # Random seed for reproducibility
    threads: int = 1  # Number of PyTorch CPU compute threads per worker
    checkpoint_every: int = 2  # Frequency (in steps) to save model checkpoints
    collective_timeout: float = 30.0  # Timeout (in seconds) for collective communication operations
    attempt_timeout: float = 120.0  # Timeout (in seconds) for individual training attempts
    max_restarts: int = 1  # Maximum number of times to restart training after a failure
    fail_step: int | None = None  # Step at which to simulate a failure (None means no failure)
    fail_rank: int = 1  # Rank at which to simulate a failure (only relevant if fail_step is set)
    device: str = "cpu"  # Device to use for training (cpu, cuda, or mps)
    dropout: float = 0.0  # Dropout rate for regularization (between 0 and 1)
    stochastic_data: bool = (
        False  # Whether to use stochastic data sampling (True) or deterministic (False)
    )
    dataset_size: int = 64  # Total number of samples in the dataset (must be >= world_size)
    straggler_rank: int = (
        1  # Rank that will simulate a straggler (only relevant if straggler_seconds > 0)
    )
    straggler_seconds: float = (
        0.0  # Duration (in seconds) for which the straggler will delay its computation
    )
    straggler_start: int = 0  # Step at which the straggler will start delaying its computation
    straggler_stop: int | None = (
        None  # Step at which the straggler will stop delaying its computation (None means no stop)
    )

    def __post_init__(self):
        # Validate fields that represent positive counts, sizes, or intervals.
        for name in (
            "steps",
            "world_size",
            "batch_size",
            "sequence_length",
            "vocab_size",
            "d_model",
            "nhead",
            "layers",
            "threads",
            "checkpoint_every",
            "dataset_size",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        # Validate integer controls that may be zero before checking their ranges below.
        for name in ("max_restarts", "fail_rank", "straggler_rank", "straggler_start"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        # Optional step boundaries use None to mean disabled or open-ended.
        for name in ("fail_step", "straggler_stop"):
            if getattr(self, name) is not None and type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer or None")
        # Validate the requested device name and the single-worker MPS constraint.
        if self.device not in {"cpu", "cuda", "mps"}:
            raise ValueError("device must be cpu, cuda or mps")
        if self.device == "mps" and self.world_size != 1:
            raise ValueError("MPS supports exactly one worker")
        # Validate model randomness and ensure every worker receives dataset examples.
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.dataset_size < self.world_size:
            raise ValueError("dataset_size must provide at least one item per rank")
        # Validate the artificial straggler's delay, worker rank, and step interval.
        if not math.isfinite(self.straggler_seconds) or self.straggler_seconds < 0:
            raise ValueError("straggler_seconds must be finite and nonnegative")
        if not 0 <= self.straggler_rank < self.world_size:
            raise ValueError("invalid straggler rank")
        if self.straggler_start < 0 or (
            self.straggler_stop is not None and self.straggler_stop <= self.straggler_start
        ):
            raise ValueError("invalid straggler step range")
        # Multi-head attention must divide the model width equally among its heads.
        if self.d_model % self.nhead:
            raise ValueError("d_model must be divisible by nhead")
        # Reject unusable optimization values and unbounded or immediate timeouts.
        if any(
            not math.isfinite(value) or value <= 0
            for value in (self.learning_rate, self.collective_timeout, self.attempt_timeout)
        ):
            raise ValueError("learning rate and timeouts must be positive")
        # Recovery controls must identify real workers and existing training steps.
        if self.max_restarts < 0 or not 0 <= self.fail_rank < self.world_size:
            raise ValueError("invalid restart budget or failure rank")
        if self.fail_step is not None and not 0 <= self.fail_step < self.steps:
            raise ValueError("fail_step must be a zero-based step within the run")

    def compatibility(self):
        """Fields whose change would invalidate deterministic checkpoint continuation."""
        # Preserve model, data, device, and worker identity. Operational controls are
        # excluded because a resumed run may safely extend its target or change its
        # checkpoint schedule, timeouts, restart budget, and injected test scenario.
        return {
            k: v
            for k, v in asdict(self).items()
            if k
            not in {
                "steps",
                "checkpoint_every",
                "collective_timeout",
                "attempt_timeout",
                "max_restarts",
                "fail_step",
                "fail_rank",
                "straggler_rank",
                "straggler_seconds",
                "straggler_start",
                "straggler_stop",
            }
        }
