"""Training loop shared by every variant."""

import logging
import math
from collections.abc import Callable, Mapping
from contextlib import ExitStack, suppress
from dataclasses import asdict, dataclass
from functools import partial
from statistics import fmean
from typing import Any, NoReturn, cast

import torch
from accelerate import Accelerator, DistributedType
from accelerate.utils import broadcast_object_list, set_seed
from torch import Tensor, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from jepalib.base import JEPAModel, Recipe
from jepalib.files import claim_folder
from jepalib.training.checkpoints import (
    check_run_folder,
    checkpoint_epoch,
    checkpoint_name,
    save_run_config,
)
from jepalib.training.config import TrainingConfig
from jepalib.training.schedules import learning_rate_at, weight_decay_at

logger = logging.getLogger(__name__)

FAILURE_NAME = "non_finite.pt"


@dataclass(frozen=True, slots=True, kw_only=True)
class EpochResult:
    """Outcome of one training epoch.

    Attributes:
        epoch: Index of the epoch.
        loss: Mean training loss.
        model: Model after the epoch, without distributed wrappers.
    """

    epoch: int
    loss: float
    model: JEPAModel


type EpochCallback = Callable[[EpochResult], None]


class Trainer[ConfigT]:
    """Trainer for any registered variant."""

    def __init__(
        self,
        recipe: Recipe[ConfigT],
        model_config: ConfigT,
        config: TrainingConfig,
        on_epoch_end: EpochCallback | None = None,
    ) -> None:
        """Build the model, data loader, and optimizer.

        Args:
            recipe: Recipe of the variant.
            model_config: Configuration of the variant.
            config: Configuration of the run.
            on_epoch_end: Function called on every process after each epoch, or None.

        Raises:
            ValueError: If the dataset is smaller than one batch, or if DeepSpeed or FSDP is used.
                DeepSpeed changes the weights before a step can be checked, and FSDP measures
                gradients only for whole models, while some variants train a part.
            FileExistsError: If the run folder holds weights of a model with other settings.
        """
        self.config = config
        self.on_epoch_end = on_epoch_end
        trackers = self._trackers()
        self.accelerator = Accelerator(
            project_dir=str(config.run_dir),
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            log_with=trackers or None,
        )
        backend = self.accelerator.distributed_type
        if backend in (DistributedType.DEEPSPEED, DistributedType.FSDP):
            raise ValueError(f"training does not support {backend.value}")
        resuming = config.resume_from_checkpoint is not None
        self._check_run_folder = partial(
            check_run_folder, recipe.name, model_config, config.run_dir, resuming=resuming
        )
        self._run_on_main(self._check_run_folder)
        if trackers:
            self._run_on_main(partial(self._init_trackers, recipe.name, model_config))

        self._save_run_config = partial(save_run_config, recipe.name, model_config, config)
        if config.seed is not None:
            set_seed(config.seed, device_specific=True)

        model = recipe.build_model(model_config)
        loader: DataLoader[Any] = DataLoader(
            recipe.build_dataset(model_config, config.path_to_data),
            batch_size=config.per_gpu_batch_size // config.gradient_accumulation_steps,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
            collate_fn=recipe.build_collate(model_config),
        )
        self.trainable_params = model.trainable_parameters()
        optimizer = torch.optim.AdamW(
            self._parameter_groups(),
            lr=config.start_lr,
            weight_decay=config.start_weight_decay,
            betas=(0.9, config.adam_beta2),
        )

        self.wrapped_model, self.optimizer, self.loader = self.accelerator.prepare(
            model, optimizer, loader
        )
        self.model: JEPAModel = self.accelerator.unwrap_model(self.wrapped_model)

        if len(self.loader) == 0:
            raise ValueError("the dataset is smaller than one batch, lower per_gpu_batch_size")

        self.steps_per_epoch = math.ceil(len(self.loader) / config.gradient_accumulation_steps)
        self.total_steps = self.steps_per_epoch * config.epochs
        self.schedule_steps = round(self.total_steps * config.schedule_scale)
        self.warmup_steps = self.steps_per_epoch * config.warmup_epochs
        self.step = 0

    def fit(self) -> JEPAModel:
        """Train the model.

        Returns:
            The trained model, without distributed wrappers.

        Raises:
            FileExistsError: If the run folder got weights of a model with other settings in the
                meantime, or if another program is using it.
        """
        with ExitStack() as claims:
            claim = partial(claim_folder, self.config.run_dir)
            self._run_on_main(lambda: claims.enter_context(claim()))
            return self._fit()

    def _run_on_main(self, action: Callable[[], object]) -> None:
        """Run something on the main process, and fail on every process if it fails there.

        Otherwise the other processes would go on and wait for the main process forever.

        Args:
            action: Function to call.

        Raises:
            Exception: What the function raised on the main process.
        """
        failure: Exception | None = None
        if self.accelerator.is_main_process:
            try:
                action()
            except Exception as error:
                failure = error
        [failure] = broadcast_object_list([failure])
        if failure is not None:
            raise failure

    def _fit(self) -> JEPAModel:
        """Train the model in a run folder that belongs to this run.

        Returns:
            The trained model, without distributed wrappers.
        """
        self._run_on_main(self._check_run_folder)
        first_epoch = self._resume()
        self._run_on_main(self._save_run_config)
        self._log_info(
            "training %s for epochs %d to %d, %d steps each",
            type(self.model).__name__,
            first_epoch,
            self.config.epochs - 1,
            self.steps_per_epoch,
        )

        for epoch in range(first_epoch, self.config.epochs):
            loss = self._train_epoch(epoch)
            self._log_info("epoch=%d loss=%.4f", epoch, loss)

            is_last_epoch = epoch == self.config.epochs - 1
            if epoch % self.config.save_checkpoint_interval == 0 or is_last_epoch:
                checkpoint = self.config.run_dir / checkpoint_name(epoch)
                self.accelerator.save_state(str(checkpoint))
                self._log_info("saved %s", checkpoint)

            if self.on_epoch_end is not None:
                self.on_epoch_end(EpochResult(epoch=epoch, loss=loss, model=self.model))

        self.accelerator.end_training()
        return self.model

    def _parameter_groups(self) -> list[dict[str, Any]]:
        """Split the trained parameters by whether weight decay applies to them.

        Returns:
            The parameters with weight decay, then those without it.
        """
        if self.config.decay_bias_and_norm:
            return [{"params": self.trainable_params}]
        matrices = [param for param in self.trainable_params if param.ndim > 1]
        vectors = [param for param in self.trainable_params if param.ndim <= 1]
        return [{"params": matrices}, {"params": vectors, "weight_decay": 0.0}]

    def _trackers(self) -> list[str]:
        """List the experiment trackers that the configuration asks for."""
        wanted = {"wandb": self.config.log_wandb, "mlflow": self.config.log_mlflow}
        return [tracker for tracker, enabled in wanted.items() if enabled]

    def _init_trackers(self, variant: str, model_config: ConfigT) -> None:
        """Start a run in the experiment trackers.

        Args:
            variant: Name of the variant.
            model_config: Configuration of the variant.
        """
        run_name = self.config.wandb_run_name or self.config.experiment_name
        self.accelerator.init_trackers(
            self.config.experiment_name,
            config={
                "variant": variant,
                **_flatten(asdict(self.config)),
                **_flatten({"model": asdict(cast(Any, model_config))}),
            },
            init_kwargs={"wandb": {"name": run_name}},
        )

    def _resume(self) -> int:
        """Restore the checkpoint named in the configuration, if any.

        Returns:
            Index of the first epoch to train.

        Raises:
            ValueError: If the optimizer of the checkpoint groups its parameters differently.
        """
        name = self.config.resume_from_checkpoint
        if name is None:
            return 0

        first_epoch = checkpoint_epoch(name) + 1
        try:
            self.accelerator.load_state(str(self.config.run_dir / name))
        except ValueError as error:
            raise ValueError(
                f"the optimizer state of {name} does not fit; runs from before weight decay "
                "skipped biases and normalization layers need decay_bias_and_norm=True"
            ) from error
        self.step = first_epoch * self.steps_per_epoch
        self._log_info("resumed from %s", name)
        return first_epoch

    def _train_epoch(self, epoch: int) -> float:
        """Train for one epoch.

        The last step can hold fewer batches than the others. Accelerate still divides its gradient
        by the configured number, so its loss is scaled up to make it a mean over its own batches.

        Args:
            epoch: Index of the epoch.

        Returns:
            The mean loss over the optimizer steps.

        Raises:
            FloatingPointError: If the loss or the gradient of a step is not finite. The weights are
                still those from before that step.
        """
        self.wrapped_model.train()
        losses: list[float] = []
        step_loss: Tensor | float = 0.0
        step_batches: list[Any] = []
        accumulation_steps = self.config.gradient_accumulation_steps
        num_batches = len(self.loader)
        tail_size = num_batches % accumulation_steps

        with tqdm(
            total=self.steps_per_epoch,
            desc=f"epoch {epoch}",
            disable=not self.accelerator.is_local_main_process,
        ) as progress_bar:
            for index, batch in enumerate(self.loader):
                group_size = tail_size if index >= num_batches - tail_size else accumulation_steps
                with self.accelerator.accumulate(self.wrapped_model):
                    loss = self.wrapped_model(batch)
                    step_loss += loss.detach() / group_size
                    if group_size != accumulation_steps:
                        loss = loss * (accumulation_steps / group_size)
                    self.accelerator.backward(loss)
                    step_batches.append(batch)
                    if self.accelerator.sync_gradients:
                        mean_loss = self.accelerator.gather_for_metrics(step_loss).mean().item()
                        grad_norm = self._clip_gradients()
                        if not self._is_usable(mean_loss, grad_norm):
                            self._fail(epoch, mean_loss, grad_norm, step_batches)
                    metrics = self._optimizer_step()

                if self.accelerator.sync_gradients:
                    metrics["grad_norm"] = grad_norm
                    metrics |= self.model.on_step_end(self.step, self.schedule_steps)
                    losses.append(mean_loss)
                    step_loss = 0.0
                    step_batches.clear()

                    self.step += 1
                    self.accelerator.log({"train_loss": mean_loss, **metrics}, step=self.step)
                    progress_bar.set_postfix({"loss": mean_loss, **metrics})
                    progress_bar.update()

        return fmean(losses)

    def _is_usable(self, loss: float, grad_norm: float) -> bool:
        """Say whether a step may change the weights.

        With fp16, gradients overflow now and then. The gradient scaler then skips the step and
        halves its scale. The rest of the step still happens, such as the update of I-JEPA's target
        encoder, because Meta's training loop does the same. Once the scale is below one, scaling
        cannot be what makes the gradient overflow, so the step counts as broken.

        Args:
            loss: Loss of the step.
            grad_norm: Gradient norm of the step.

        Returns:
            Whether the loss is finite, and the gradient too unless a scaler can still help.
        """
        scaler = self.accelerator.scaler
        can_rescale = scaler is not None and scaler.get_scale() >= 1
        return math.isfinite(loss) and (math.isfinite(grad_norm) or can_rescale)

    def _clip_gradients(self) -> float:
        """Limit the gradient norm, if the configuration asks for it.

        Returns:
            The gradient norm before clipping.
        """
        limit = self.config.max_grad_norm if self.config.max_grad_norm is not None else math.inf
        norm = self.accelerator.clip_grad_norm_(self.trainable_params, limit)
        return cast(Tensor, norm).item()

    def _fail(self, epoch: int, loss: float, grad_norm: float, batches: list[Any]) -> NoReturn:
        """Find out where a step that is not finite broke, save it if asked to, and stop.

        The forward pass is repeated with the same weights and batches. If it is finite this time,
        the inputs and weights are not enough to explain the failure. Every process repeats all of
        its batches, because the processes wait for each other in LeJEPA's loss. The saved state is
        from before that, since batch normalization changes in every forward pass. A process that
        cannot repeat its batches stops without waiting for the others, which may be waiting for it.

        Args:
            epoch: Index of the epoch.
            loss: Loss of the step.
            grad_norm: Gradient norm of the step.
            batches: Batches of the step on this process.

        Raises:
            FloatingPointError: Always.
        """
        is_saved = self.config.save_failed_step and self.accelerator.is_main_process
        state = {
            name: value.to("cpu", copy=True)
            for name, value in (self.model.state_dict().items() if is_saved else ())
        }
        modules: list[str | None] = []
        fallback = "nothing when the forward pass is repeated"
        try:
            modules.extend(self._first_non_finite_module(batch) for batch in batches)
        except RuntimeError:
            logger.exception("could not repeat the forward pass")
            fallback = "unknown, because the forward pass could not be repeated"
        if is_saved:
            self._save_failure({"model": state, "batches": batches})
        if len(modules) == len(batches):
            self.accelerator.wait_for_everyone()

        origin = next(
            (
                f"the output of {module} in batch {index} of the step"
                for index, module in enumerate(modules)
                if module is not None
            ),
            fallback,
        )
        broken = [
            name
            for name, param in self.model.named_parameters()
            if param.grad is not None and not param.grad.isfinite().all()
        ]
        raise FloatingPointError(
            f"epoch {epoch}, step {self.step}: loss={loss}, grad_norm={grad_norm}; not finite: "
            f"{origin}; {len(broken)} gradients" + (f", such as {broken[0]}" if broken else "")
        )

    def _save_failure(self, record: dict[str, Any]) -> None:
        """Save a failed step, or log why that did not work.

        Args:
            record: Weights and batches of the step.
        """
        path = self.config.run_dir / FAILURE_NAME
        unfinished = path.with_suffix(".tmp")
        try:
            torch.save(record, unfinished)
            unfinished.replace(path)
        except OSError, RuntimeError:
            with suppress(OSError):
                unfinished.unlink(missing_ok=True)
            logger.exception("could not save the failed step to %s", path)
        else:
            logger.error("saved the weights and batches of the failed step to %s", path)

    @torch.no_grad()
    def _first_non_finite_module(self, batch: Any) -> str | None:
        """Repeat a forward pass and look for the first output that is not finite.

        Args:
            batch: Batch on the device of the model.

        Returns:
            The name of the innermost module that finished first with such an output, "the loss" if
            only the loss is affected, or None if everything is finite.
        """
        found: list[str] = []

        def check(name: str, output: Any) -> None:
            """Remember a module whose output is not finite."""
            if isinstance(output, Tensor) and not output.isfinite().all():
                found.append(name)

        def watch(name: str) -> Callable[[nn.Module, Any, Any], None]:
            """Build the hook of one module."""
            return lambda module, args, output: check(name, output)

        hooks = [
            module.register_forward_hook(watch(name))
            for name, module in self.model.named_modules()
            if name
        ]
        try:
            with self.accelerator.autocast():
                check("the loss", self.model(batch))
        finally:
            for hook in hooks:
                hook.remove()
        return found[0] if found else None

    def _optimizer_step(self) -> dict[str, float]:
        """Apply the scheduled hyperparameters and update the weights.

        Accelerate skips the update while gradients are still accumulating.

        Returns:
            The learning rate and weight decay.
        """
        learning_rate = learning_rate_at(
            self.step,
            warmup_steps=self.warmup_steps,
            total_steps=self.schedule_steps,
            start_lr=self.config.start_lr,
            peak_lr=self.config.learning_rate,
            final_lr=self.config.final_lr,
        )
        weight_decay = weight_decay_at(
            self.step,
            total_steps=self.schedule_steps,
            start=self.config.start_weight_decay,
            final=self.config.final_weight_decay,
        )
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        self.optimizer.param_groups[0]["weight_decay"] = weight_decay

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return {"learning_rate": learning_rate, "weight_decay": weight_decay}

    def _log_info(self, message: str, *args: object) -> None:
        """Log a message once per run instead of once per process.

        Args:
            message: Message with %-style placeholders.
            *args: Values of the placeholders.
        """
        if self.accelerator.is_main_process:
            logger.info(message, *args)


def train[ConfigT](
    recipe: Recipe[ConfigT],
    model_config: ConfigT,
    config: TrainingConfig,
    on_epoch_end: EpochCallback | None = None,
) -> JEPAModel:
    """Train one variant.

    Args:
        recipe: Recipe of the variant.
        model_config: Configuration of the variant.
        config: Configuration of the run.
        on_epoch_end: Function called on every process after each epoch, or None.

    Returns:
        The trained model.
    """
    return Trainer(recipe, model_config, config, on_epoch_end).fit()


def _flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, int | float | str]:
    """Flatten a nested configuration into values that every tracker accepts.

    Args:
        values: Configuration values, with nested configurations as mappings.
        prefix: Text to put before every name.

    Returns:
        Numbers and strings by dotted name.
    """
    flat: dict[str, int | float | str] = {}
    for name, value in values.items():
        if isinstance(value, Mapping):
            flat |= _flatten(value, f"{prefix}{name}.")
        else:
            flat[f"{prefix}{name}"] = value if isinstance(value, (int, float)) else str(value)
    return flat
