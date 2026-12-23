from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from accelerate.state import AcceleratorState, GradientState
from torch.utils.data import DataLoader

import jepalib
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
from jepalib.tuning.sweep import run_trial
from jepalib.variants.ijepa import IJEPAConfig, IJEPAMaskSampler, PatchMasks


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
    sample = IJEPAMaskSampler.sample

    def watch(
        self: IJEPAMaskSampler, batch_size: int, size_generator: torch.Generator | None = None
    ) -> PatchMasks:
        assert size_generator is not None
        seeds.append(size_generator.initial_seed())
        return sample(self, batch_size, size_generator)

    monkeypatch.setattr(IJEPAMaskSampler, "sample", watch)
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
