import json
import math
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch
from accelerate import Accelerator
from accelerate.state import AcceleratorState, GradientState

import jepalib
from jepalib.base import SearchRange
from jepalib.evaluation import KNNConfig, evaluate_knn, score_knn
from jepalib.training import (
    EpochResult,
    Trainer,
    TrainingConfig,
    learning_rate_at,
    load_model,
    weight_decay_at,
)
from jepalib.tuning.sweep import (
    SweepConfig,
    SweepResult,
    _record_loss,
    _write_results,
    replace_fields,
    run_trial,
    sweep,
)
from jepalib.variants.ijepa import IJEPA, IJEPAConfig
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


def test_schedule_scale_stretches_the_schedules(
    tiny_config: IJEPAConfig, training_config: TrainingConfig
) -> None:
    config = replace(training_config, schedule_scale=1.25)
    trainer = Trainer(jepalib.get_recipe("ijepa"), tiny_config, config)
    assert (trainer.total_steps, trainer.schedule_steps) == (4, 5)
    trainer.fit()

    group = trainer.optimizer.param_groups[0]
    expected = learning_rate_at(
        3, warmup_steps=0, total_steps=5, start_lr=1e-4, peak_lr=1e-3, final_lr=1e-6
    )
    assert group["lr"] == pytest.approx(expected)
    assert group["weight_decay"] == pytest.approx(
        weight_decay_at(3, total_steps=5, start=0.04, final=0.4)
    )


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
    config = replace(training_config, gradient_accumulation_steps=2)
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


def test_diverging_setting_loses_instead_of_ending_the_sweep(
    tiny_config: IJEPAConfig, training_config: TrainingConfig
) -> None:
    metrics = run_trial(
        {"training": {"learning_rate": float("nan")}},
        jepalib.get_recipe("ijepa"),
        tiny_config,
        training_config,
        KNNConfig(k=1),
        seeds=1,
    )
    assert metrics["knn_top1"] == 0.0


def test_real_sweep_reports_every_trial_when_it_ends(
    tiny_config: IJEPAConfig, training_config: TrainingConfig
) -> None:
    pytest.importorskip("ray")
    ended: list[dict[str, Any]] = []
    trained: list[int] = []

    def record(trial: dict[str, Any]) -> None:
        ended.append(trial)
        trained.append(len(list(training_config.working_directory.rglob("model.safetensors"))))

    sweep(
        jepalib.get_recipe("ijepa"),
        tiny_config,
        training_config,
        SweepConfig(num_trials=4, seeds=1, cpus_per_trial=10_000, gpus_per_trial=0),
        KNNConfig(k=1),
        {"training": {"epochs": SearchRange(low=-2, high=2, integer=True)}},
        on_trial_end=record,
    )
    assert trained[0] < trained[-1]
    assert json.loads((training_config.run_dir / "sweep.json").read_text())["trials"] == ended
    assert len(ended) == 4
    assert {trial["params"]["training"]["epochs"] > 0 for trial in ended} == {True, False}
    for trial in ended:
        epochs = trial["params"]["training"]["epochs"]
        run_dir = training_config.working_directory / trial["experiment_name"] / "seed_0"
        weights = run_dir / f"checkpoint_{epochs - 1}" / "model.safetensors"
        worked = epochs > 0
        assert weights.is_file() == worked
        assert ("error" in trial) != worked


def test_sweep_results_are_replaced_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    result = SweepResult(params={"training": {"learning_rate": 1e-3}}, metrics={"knn_top1": 0.5})
    trials = [{"params": result.params, "metrics": result.metrics}]
    winner = {"variant": "lejepa", "training": {"path_to_data": tmp_path}}
    _write_results(tmp_path, result, trials, winner)
    written = (tmp_path / "sweep.json").read_text()
    winner["training"] = {"path_to_data": str(tmp_path)}
    assert json.loads(written) == trials[0] | {"winner": winner, "trials": trials}

    write = Path.write_text

    def break_off(path: Path, text: str, encoding: str) -> int:
        write(path, text[:1], encoding)
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", break_off)
    with pytest.raises(OSError, match="disk full"):
        _write_results(tmp_path, result, [], {"variant": "ijepa"})
    assert '"variant": "ijepa"' in caplog.text
    assert [path.read_text() for path in tmp_path.iterdir()] == [written]


def test_epochs_with_a_broken_loss_end_a_trial() -> None:
    losses: list[float] = []
    for loss in (1.0, math.nan):
        result = EpochResult(epoch=0, loss=loss, metrics={}, model=Mock())
        if math.isfinite(loss):
            _record_loss(losses, result)
        else:
            with pytest.raises(FloatingPointError, match="the loss is nan in epoch 0"):
                _record_loss(losses, result)
    assert losses == [1.0]


def test_epochs_report_the_mean_of_what_was_logged(
    tiny_config: IJEPAConfig, training_config: TrainingConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: list[dict[str, float]] = []
    results: list[EpochResult] = []
    monkeypatch.setattr(Accelerator, "log", lambda self, values, **kwargs: logged.append(values))
    jepalib.train(jepalib.get_recipe("ijepa"), tiny_config, training_config, results.append)
    steps = len(logged) // len(results)
    assert steps > 1
    for index, result in enumerate(results):
        epoch = logged[index * steps : (index + 1) * steps]
        assert result.loss == pytest.approx(fmean(step["train_loss"] for step in epoch))
        for name in ("embedding_std", "effective_rank", "grad_norm"):
            assert result.metrics[name] == pytest.approx(fmean(step[name] for step in epoch))


def test_swept_fields_reach_nested_configurations() -> None:
    config = LeJEPAConfig()
    changed = replace_fields(config, {"sigreg_weight": 0.1, "encoder.drop_path": 0.2})
    assert (changed.sigreg_weight, changed.encoder.drop_path) == (0.1, 0.2)
    assert changed.encoder.depth == config.encoder.depth
    assert changed.views == config.views


def test_lejepa_search_space_names_existing_fields(training_config: TrainingConfig) -> None:
    space = jepalib.get_recipe("lejepa").search_space()
    replace_fields(LeJEPAConfig(), {name: value.low for name, value in space["model"].items()})
    replace_fields(training_config, {name: value.low for name, value in space["training"].items()})
