from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from accelerate import Accelerator, DistributedType
from accelerate.state import AcceleratorState, GradientState
from torch.utils.data import DataLoader

import jepalib
import jepalib.training.trainer as trainer_module
from jepalib.base import StepCollate
from jepalib.evaluation import KNNConfig, evaluate_knn, score_knn
from jepalib.training import (
    EpochResult,
    Trainer,
    TrainingConfig,
    learning_rate_at,
    load_model,
    weight_decay_at,
)
from jepalib.training.checkpoints import CONFIG_NAME, save_run_config
from jepalib.tuning.sweep import run_trial
from jepalib.variants.ijepa import IJEPA, IJEPAConfig, IJEPAMaskSampler, PatchMasks
from jepalib.variants.lejepa import LeJEPAConfig


@pytest.fixture
def training_config(image_folder: Path, tmp_path: Path) -> TrainingConfig:
    AcceleratorState._reset_state(True)
    GradientState._reset_state()
    return TrainingConfig(
        experiment_name="run",
        path_to_data=image_folder,
        working_directory=tmp_path,
        epochs=2,
        warmup_epochs=0,
        per_gpu_batch_size=4,
        num_workers=0,
        seed=0,
    )


def test_train_then_load(tiny_config: IJEPAConfig, training_config: TrainingConfig) -> None:
    recipe = jepalib.get_recipe("ijepa")
    results: list[EpochResult] = []
    trained = jepalib.train(recipe, tiny_config, training_config, results.append)

    loaded = load_model(training_config.run_dir / "checkpoint_1")
    images = torch.randn(1, 3, 32, 32)

    assert [result.epoch for result in results] == [0, 1]
    assert loaded.config == tiny_config
    torch.testing.assert_close(loaded.encode(images), trained.cpu().encode(images))


def test_interrupted_run_config_update_preserves_previous_config(
    tiny_config: IJEPAConfig, training_config: TrainingConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_run_config("ijepa", tiny_config, training_config)
    path = training_config.run_dir / CONFIG_NAME
    original = path.read_bytes()

    def interrupt(source: Path, target: Path) -> Path:
        assert Path(target) == path
        raise OSError("interrupted before publishing the config")

    updated = replace(training_config, save_failed_step=True)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            save_run_config("ijepa", tiny_config, updated)

    assert path.read_bytes() == original
    save_run_config("ijepa", tiny_config, updated)
    assert path.read_bytes() != original


def test_schedule_scale_stretches_the_schedules(
    tiny_config: IJEPAConfig, training_config: TrainingConfig
) -> None:
    config = replace(training_config, schedule_scale=1.25)
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, config)
    assert (trainer.total_steps, trainer.schedule_steps) == (4, 5)
    trainer.fit()

    group = trainer.optimizer.param_groups[0]
    expected = learning_rate_at(
        4, warmup_steps=0, total_steps=5, start_lr=1e-4, peak_lr=1e-3, final_lr=1e-6
    )
    assert group["lr"] == pytest.approx(expected)
    assert group["weight_decay"] == pytest.approx(
        weight_decay_at(4, total_steps=5, start=0.04, final=0.4)
    )


@pytest.mark.parametrize("position", [0, 1])
def test_first_step_starts_at_the_chosen_schedule_position(
    tiny_config: IJEPAConfig, training_config: TrainingConfig, position: int
) -> None:
    config = replace(training_config, warmup_epochs=1, first_schedule_step=position)
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, config)
    metrics = trainer._optimizer_step()
    assert trainer.warmup_steps == 2
    assert metrics["learning_rate"] == pytest.approx(1e-4 + 9e-4 * position / 2)
    assert metrics["weight_decay"] == pytest.approx(
        weight_decay_at(position, total_steps=4, start=0.04, final=0.4)
    )


def test_variants_follow_the_schedule_position_of_their_authors() -> None:
    assert "first_schedule_step" not in jepalib.get_recipe("ijepa").training_defaults
    assert "first_schedule_step" not in jepalib.get_recipe("vjepa").training_defaults
    assert jepalib.get_recipe("lejepa").training_defaults["first_schedule_step"] == 0


class Sizes(StepCollate):
    """Collate function that returns the number it draws for a step."""

    def __call__(self, samples: Sequence[int]) -> tuple[list[int], int]:
        generator = self.step_generator()
        assert generator is not None
        return list(samples), generator.initial_seed()


@pytest.mark.parametrize("num_workers", [0, 2, 3])
def test_batches_of_a_step_share_their_choices(num_workers: int) -> None:
    collate = Sizes()
    loader: DataLoader[Any] = DataLoader(
        cast(Any, range(14)), batch_size=2, num_workers=num_workers, collate_fn=collate
    )
    for first_step in (0, 3):
        collate.start_epoch(first_step, batches_per_step=3)
        steps = [step for _, step in loader]
        assert steps == [first_step + step for step in (0, 0, 0, 1, 1, 1, 2)]


def test_trainer_gives_all_batches_of_a_step_the_same_mask_size(
    tiny_config: IJEPAConfig, training_config: TrainingConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeds: list[int] = []
    sizes: list[tuple[int, int]] = []
    sample, sample_size = IJEPAMaskSampler.sample, IJEPAMaskSampler._sample_block_size

    def watch(
        self: IJEPAMaskSampler, batch_size: int, size_generator: torch.Generator | None = None
    ) -> PatchMasks:
        assert size_generator is not None
        seeds.append(size_generator.initial_seed())
        torch.manual_seed(len(seeds))
        return sample(self, batch_size, size_generator)

    def watch_size(self: IJEPAMaskSampler, *args: Any) -> tuple[int, int]:
        sizes.append(sample_size(self, *args))
        return sizes[-1]

    monkeypatch.setattr(IJEPAMaskSampler, "sample", watch)
    monkeypatch.setattr(IJEPAMaskSampler, "_sample_block_size", watch_size)
    config = replace(training_config, gradient_accumulation_steps=2, num_workers=0)
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, config)
    trainer.fit()
    batches = len(trainer.loader)
    expected = [
        epoch * trainer.steps_per_epoch + batch // 2
        for epoch in range(config.epochs)
        for batch in range(batches)
    ]
    assert batches > 1
    assert seeds == expected
    pairs = list(zip(sizes[::2], sizes[1::2], strict=True))
    assert len(set(pairs)) > 1
    assert all(len({pairs[i] for i, s in enumerate(seeds) if s == seed}) == 1 for seed in seeds)


def test_weight_decay_skips_biases_and_norms(
    tiny_config: IJEPAConfig, training_config: TrainingConfig
) -> None:
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, training_config)
    trainer.fit()
    decayed, others = trainer.optimizer.param_groups
    assert decayed["weight_decay"] > 0.04
    assert others["weight_decay"] == 0
    assert decayed["lr"] == others["lr"]

    names = {id(parameter): name for name, parameter in trainer.model.named_parameters()}
    decayed_names = {names[id(parameter)] for parameter in decayed["params"]}
    other_names = {names[id(parameter)] for parameter in others["params"]}
    assert "predictor.mask_token" in decayed_names
    assert not any("norm" in name or name.endswith("bias") for name in decayed_names)
    assert all("norm" in name or name.endswith("bias") for name in other_names)
    assert len(decayed_names | other_names) == len(trainer.trainable_params)


def test_older_runs_resume_with_decay_on_everything(
    tiny_config: IJEPAConfig, training_config: TrainingConfig
) -> None:
    recipe = jepalib.get_recipe("ijepa")
    older = replace(training_config, decay_bias_and_norm=True, adam_beta2=0.95, epochs=1)
    jepalib.train(recipe, tiny_config, older)

    resumed = replace(training_config, resume_from_checkpoint="checkpoint_0")
    with pytest.raises(ValueError, match="decay_bias_and_norm=True"):
        jepalib.train(recipe, tiny_config, resumed)

    trainer = Trainer(recipe, tiny_config, replace(resumed, decay_bias_and_norm=True))
    trainer.fit()
    assert trainer.optimizer.param_groups[0]["betas"] == (0.9, 0.95)


@pytest.mark.parametrize("limit", [None, 1e-6])
def test_gradients_are_clipped_only_on_request(
    tiny_config: IJEPAConfig, training_config: TrainingConfig, limit: float | None
) -> None:
    config = replace(training_config, max_grad_norm=limit)
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, config)
    norms: list[float] = []
    trainer.optimizer.optimizer.register_step_pre_hook(
        lambda optimizer, args, kwargs: norms.append(
            sum(
                p.grad.square().sum().item() for p in trainer.trainable_params if p.grad is not None
            )
            ** 0.5
        )
    )
    trainer.fit()
    assert all(norm > 1e-4 if limit is None else norm < 1.01e-6 for norm in norms)


@pytest.mark.parametrize(("num_batches", "expected_steps"), [(3, 1), (4, 1), (5, 2), (6, 2)])
def test_partial_accumulation_step_averages_loss_and_gradients(
    tiny_config: IJEPAConfig,
    training_config: TrainingConfig,
    monkeypatch: pytest.MonkeyPatch,
    num_batches: int,
    expected_steps: int,
) -> None:
    images = sorted(
        (training_config.path_to_data / "train").glob("*/*.png"),
        key=lambda image: (image.name, image.parent.name),
    )
    for image in images[num_batches:]:
        image.unlink()
    config = replace(training_config, epochs=1, gradient_accumulation_steps=4)
    results: list[EpochResult] = []
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, config, results.append)
    parameter = cast(IJEPA, trainer.model).predictor.mask_token

    def loss_for_batch(batch: object) -> torch.Tensor:
        value = parameter.flatten()[0]
        return 2.0 + (value - value.detach())

    monkeypatch.setattr(trainer.wrapped_model, "forward", loss_for_batch)
    grads: list[float] = []
    trainer.optimizer.optimizer.register_step_pre_hook(
        lambda optimizer, args, kwargs: grads.append(parameter.grad.flatten()[0].item())
    )
    trainer.fit()

    assert grads == pytest.approx([1.0] * expected_steps)
    assert results[0].loss == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("module_name", "origin"),
    [
        ("predictor.blocks.0.mlp.fc1", "predictor.blocks.0.mlp.fc1 in batch 1"),
        ("predictor.output_proj", "predictor.output_proj in batch 1"),
        (None, "the loss in batch 1"),
    ],
)
def test_training_stops_before_a_broken_step_changes_the_weights(
    tiny_config: IJEPAConfig,
    training_config: TrainingConfig,
    module_name: str | None,
    origin: str,
) -> None:
    config = replace(training_config, gradient_accumulation_steps=2, save_failed_step=True)
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, config)
    model = cast(IJEPA, trainer.model)
    broken_batch: list[torch.Tensor] = []
    before: dict[str, torch.Tensor] = {}

    def is_broken(images: torch.Tensor) -> bool:
        if trainer.step == 1 and len(before) == 0:
            before.update({name: value.clone() for name, value in model.state_dict().items()})
            return False
        if trainer.step == 1 and not broken_batch:
            broken_batch.append(images.clone())
        return bool(broken_batch) and torch.equal(images, broken_batch[0])

    state = {"broken": False}
    model.target_encoder.register_forward_pre_hook(
        lambda module, args: state.update(broken=is_broken(args[0]))
    )
    if module_name is None:
        distance = model.distance
        model.distance = lambda predictions, targets: (
            distance(predictions, targets) * (torch.nan if state["broken"] else 1.0)
        )
    else:
        model.get_submodule(module_name).register_forward_hook(
            lambda module, args, output: output * torch.nan if state["broken"] else output
        )

    with pytest.raises(FloatingPointError, match=origin):
        trainer.fit()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    saved = torch.load(config.run_dir / "non_finite.pt", weights_only=False)
    assert torch.equal(saved["batches"][1].images, broken_batch[0])


class ScalingAccelerator(Accelerator):
    """Accelerator that scales on the CPU, where fp16 does not."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.scaler = torch.amp.GradScaler("cpu", init_scale=2.0)


def test_a_gradient_scaler_skips_an_overflow_without_stopping_the_run(
    tiny_config: IJEPAConfig, training_config: TrainingConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trainer_module, "Accelerator", ScalingAccelerator)
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, training_config)
    model = cast(IJEPA, trainer.model)
    factors = iter([torch.inf])
    model.predictor.output_proj.weight.register_hook(lambda grad: grad * next(factors, 1.0))

    trainer.fit()

    scaler = trainer.accelerator.scaler
    assert scaler is not None and scaler.get_scale() == 1.0
    assert all(value.isfinite().all() for value in model.state_dict().values())


def test_a_gradient_scaler_does_not_hide_a_gradient_that_stays_broken(
    tiny_config: IJEPAConfig, training_config: TrainingConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trainer_module, "Accelerator", ScalingAccelerator)
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, training_config)
    model = cast(IJEPA, trainer.model)
    model.predictor.output_proj.weight.register_hook(lambda grad: grad * torch.nan)
    with pytest.raises(FloatingPointError, match="step 2: .*grad_norm=nan"):
        trainer.fit()


def test_a_gradient_scaler_does_not_allow_infinite_loss_with_finite_gradients(
    tiny_config: IJEPAConfig, training_config: TrainingConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trainer_module, "Accelerator", ScalingAccelerator)
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, training_config)
    model = cast(IJEPA, trainer.model)
    distance = model.distance
    # Adding a constant leaves the loss gradient finite, so the scaler alone would step.
    model.distance = lambda predictions, targets: distance(predictions, targets) + torch.inf
    before = {name: value.clone() for name, value in model.state_dict().items()}

    with pytest.raises(FloatingPointError, match=r"step 0: loss=inf, grad_norm=[0-9]"):
        trainer.fit()

    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_measuring_the_gradient_norm_leaves_huge_gradients_alone(
    tiny_config: IJEPAConfig, training_config: TrainingConfig
) -> None:
    config = replace(training_config, max_grad_norm=None)
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, config)
    for param in trainer.trainable_params:
        param.grad = torch.full_like(param, 1e20)
    assert trainer._clip_gradients() == torch.inf
    for param in trainer.trainable_params:
        assert param.grad is not None and (param.grad == 1e20).all()


def test_a_failed_diagnosis_does_not_hide_the_failed_step(
    tiny_config: IJEPAConfig, training_config: TrainingConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(trainer: Trainer[IJEPAConfig], batch: object) -> str | None:
        raise RuntimeError("device error")

    config = replace(training_config, save_failed_step=True)
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, config)
    model = cast(IJEPA, trainer.model)
    model.predictor.output_proj.weight.register_hook(lambda grad: grad * torch.nan)
    monkeypatch.setattr(Trainer, "_first_non_finite_module", fail)
    with pytest.raises(FloatingPointError, match="unknown, because"):
        trainer.fit()
    assert (config.run_dir / "non_finite.pt").exists()


def test_a_failed_save_does_not_hide_the_failed_step(
    tiny_config: IJEPAConfig, training_config: TrainingConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fill_the_disk(record: object, path: Path) -> None:
        path.write_bytes(b"partial")
        raise OSError("no space left on device")

    config = replace(training_config, save_failed_step=True)
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, config)
    model = cast(IJEPA, trainer.model)
    model.predictor.output_proj.weight.register_hook(lambda grad: grad * torch.nan)
    monkeypatch.setattr("jepalib.training.trainer.torch.save", fill_the_disk)
    with pytest.raises(FloatingPointError, match="grad_norm=nan"):
        trainer.fit()
    assert not list(config.run_dir.glob("non_finite.*"))


@pytest.mark.parametrize("backend", [DistributedType.DEEPSPEED, DistributedType.FSDP])
def test_backends_that_hide_the_step_are_refused(
    tiny_config: IJEPAConfig,
    training_config: TrainingConfig,
    monkeypatch: pytest.MonkeyPatch,
    backend: DistributedType,
) -> None:
    monkeypatch.setattr(Accelerator, "distributed_type", backend)
    with pytest.raises(ValueError, match="does not support"):
        Trainer(jepalib.get_recipe("ijepa"), tiny_config, training_config)


def test_a_failed_step_is_saved_as_it_was_before_the_diagnosis(
    tiny_lejepa_config: LeJEPAConfig, training_config: TrainingConfig
) -> None:
    config = replace(training_config, save_failed_step=True)
    trainer = Trainer(jepalib.get_recipe("lejepa"), tiny_lejepa_config, config)
    first = next(param for param in trainer.trainable_params if param.requires_grad)
    first.register_hook(lambda grad: grad * torch.nan)
    with pytest.raises(FloatingPointError, match="nothing when the forward pass is repeated"):
        trainer.fit()
    saved = torch.load(config.run_dir / "non_finite.pt", weights_only=False)["model"]
    counters = [value for name, value in saved.items() if name.endswith("num_batches_tracked")]
    assert counters and all(value == 1 for value in counters)


def test_training_says_when_a_failure_does_not_repeat(
    tiny_config: IJEPAConfig, training_config: TrainingConfig
) -> None:
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, training_config)
    model = cast(IJEPA, trainer.model)
    distance = model.distance
    factors = iter([torch.nan])
    model.distance = lambda predictions, targets: (
        distance(predictions, targets) * next(factors, 1.0)
    )
    with pytest.raises(FloatingPointError, match="nothing when the forward pass is repeated"):
        trainer.fit()
    assert not (training_config.run_dir / "non_finite.pt").exists()


def test_resumed_training_repeats_the_same_steps(
    tiny_config: IJEPAConfig, training_config: TrainingConfig
) -> None:
    recipe = jepalib.get_recipe("ijepa")
    config = replace(training_config, epochs=3, save_checkpoint_interval=1, num_workers=2)
    whole = jepalib.train(recipe, tiny_config, config)
    expected = {name: value.clone() for name, value in whole.state_dict().items()}

    torch.manual_seed(123)
    resumed = replace(config, resume_from_checkpoint="checkpoint_0")
    repeated = jepalib.train(recipe, tiny_config, resumed)
    for name, value in repeated.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)


def test_train_rejects_datasets_below_one_batch(
    tiny_config: IJEPAConfig, image_folder: Path, tmp_path: Path
) -> None:
    config = TrainingConfig(
        experiment_name="run", path_to_data=image_folder, working_directory=tmp_path, num_workers=0
    )
    with pytest.raises(ValueError, match="smaller than one batch"):
        jepalib.train(jepalib.get_recipe("ijepa"), tiny_config, config)


def test_knn_separates_obvious_clusters() -> None:
    train = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    labels = torch.tensor([0, 0, 1, 1])
    queries = torch.tensor([[1.0, 0.05], [0.05, 1.0]])
    assert score_knn(train, labels, queries, torch.tensor([0, 1]), k=2).top1 == 1.0
    assert score_knn(train, labels, queries, torch.tensor([1, 0]), k=2).top1 == 0.0


def test_evaluation_requires_matching_classes(tiny_config: IJEPAConfig, image_folder: Path) -> None:
    (image_folder / "val" / "class_1").rename(image_folder / "val" / "other")
    recipe = jepalib.get_recipe("ijepa")
    with pytest.raises(ValueError, match="same classes"):
        evaluate_knn(recipe.build_model(tiny_config), recipe, tiny_config, image_folder)


def test_sweep_trial_averages_seeds(
    tiny_config: IJEPAConfig, training_config: TrainingConfig
) -> None:
    metrics = run_trial(
        {"training": {"learning_rate": 5e-4}},
        jepalib.get_recipe("ijepa"),
        tiny_config,
        training_config,
        KNNConfig(k=1),
        seeds=2,
    )
    assert set(metrics) == {"knn_top1", "knn_top1_std", "train_loss"}
    assert (training_config.run_dir / "seed_1" / "config.json").is_file()
