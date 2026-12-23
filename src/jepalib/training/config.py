"""Configuration of a training run."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingConfig:
    """Data, optimization, and output of a training run.

    The command line turns every field into a flag of the same name.

    Attributes:
        run_dir: Folder that receives the configuration and checkpoints.
    """

    experiment_name: str = field(metadata={"help": "Name of the run and of its output folder"})
    path_to_data: Path = field(
        metadata={"help": "Data root, with a train folder holding one subfolder per class"}
    )
    working_directory: Path = field(metadata={"help": "Folder that holds all runs"})

    epochs: int = field(default=300, metadata={"help": "Number of epochs"})
    warmup_epochs: int = field(default=15, metadata={"help": "Epochs of linear LR warmup"})
    per_gpu_batch_size: int = field(
        default=512, metadata={"help": "Samples per process and optimizer step"}
    )
    gradient_accumulation_steps: int = field(
        default=1, metadata={"help": "Batches that each optimizer step is split into"}
    )
    start_lr: float = field(default=1e-4, metadata={"help": "LR at the start of warmup"})
    learning_rate: float = field(default=1e-3, metadata={"help": "Peak LR at the end of warmup"})
    final_lr: float = field(default=1e-6, metadata={"help": "LR at the end of cosine decay"})
    start_weight_decay: float = field(
        default=0.04, metadata={"help": "Weight decay at the start of training"}
    )
    final_weight_decay: float = field(
        default=0.4, metadata={"help": "Weight decay at the end of training"}
    )
    decay_bias_and_norm: bool = field(
        default=False,
        metadata={"help": "Apply weight decay to biases and normalization layers too"},
    )
    adam_beta2: float = field(
        default=0.999, metadata={"help": "Decay rate of AdamW's squared gradient average"}
    )
    max_grad_norm: float | None = field(
        default=None, metadata={"help": "Gradient norm limit, no clipping by default"}
    )

    schedule_scale: float = field(
        default=1.0,
        metadata={"help": "Length of the LR, weight decay, and EMA schedules, relative to the run"},
    )
    first_schedule_step: int = field(
        default=1,
        metadata={
            "help": "Position of the first step on the LR and weight decay schedules: 1 as in "
            "Meta's code, which moves the schedules before each step, or 0"
        },
    )

    save_checkpoint_interval: int = field(
        default=10, metadata={"help": "Epochs between checkpoints"}
    )
    resume_from_checkpoint: str | None = field(
        default=None, metadata={"help": "Checkpoint of this run to continue from: checkpoint_9"}
    )
    save_failed_step: bool = field(
        default=False,
        metadata={"help": "Save weights and training batches of a step with a non-finite number"},
    )
    num_workers: int = field(default=16, metadata={"help": "Data loading processes"})
    seed: int | None = field(default=None, metadata={"help": "Random seed, unset by default"})

    log_wandb: bool = field(default=False, metadata={"help": "Track the run in Weights & Biases"})
    log_mlflow: bool = field(default=False, metadata={"help": "Track the run in MLflow"})
    wandb_run_name: str | None = field(
        default=None, metadata={"help": "Weights & Biases run name, the experiment name by default"}
    )

    def __post_init__(self) -> None:
        """Validate the step counts and the schedule length."""
        for name in ("epochs", "gradient_accumulation_steps", "save_checkpoint_interval"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must not be negative, got {self.warmup_epochs}")
        if self.first_schedule_step not in (0, 1):
            raise ValueError(f"first_schedule_step must be 0 or 1, got {self.first_schedule_step}")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError(f"max_grad_norm must be positive, got {self.max_grad_norm}")
        if self.schedule_scale < 1.0:
            raise ValueError(f"schedule_scale must be at least 1, got {self.schedule_scale}")
        if self.per_gpu_batch_size < self.gradient_accumulation_steps:
            raise ValueError(
                f"per_gpu_batch_size ({self.per_gpu_batch_size}) must be at least "
                f"gradient_accumulation_steps ({self.gradient_accumulation_steps})"
            )

    @property
    def run_dir(self) -> Path:
        """Folder that receives the configuration and checkpoints."""
        return self.working_directory / self.experiment_name
