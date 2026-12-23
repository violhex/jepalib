import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from accelerate.state import AcceleratorState, GradientState

import jepalib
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
    SweepResult,
    _record_trial,
    _write_results,
    replace_fields,
    run_trial,
)
from jepalib.variants.ijepa import IJEPAConfig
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


def test_finished_trials_are_added_to_a_file(tmp_path: Path) -> None:
    path = tmp_path / "finished_trials.jsonl"
    trials = [
        {"params": {"training": {"learning_rate": rate}}, "metrics": {"knn_top1": 0.5}}
        for rate in (1e-3, 2e-3)
    ]
    for trial in trials:
        _record_trial(path, trial["params"], trial["metrics"])
    assert [json.loads(line) for line in path.read_text().splitlines()] == trials
    _record_trial(tmp_path / "missing" / "file", {}, {})


@pytest.mark.skipif(sys.platform == "win32", reason="needs a limit on the size of files")
def test_trial_that_does_not_fit_leaves_no_partial_line(tmp_path: Path) -> None:
    path = tmp_path / "finished_trials.jsonl"
    path.write_text('{"params": {}}\n')
    code = (
        "import resource, signal, sys; from pathlib import Path;"
        "from jepalib.tuning.sweep import _record_trial;"
        "signal.signal(signal.SIGXFSZ, signal.SIG_IGN);"
        "resource.setrlimit(resource.RLIMIT_FSIZE, (25, 25));"
        "_record_trial(Path(sys.argv[1]), {'training': {}}, {'knn_top1': 0.5})"
    )
    subprocess.run([sys.executable, "-c", code, path], check=True, timeout=60)
    assert path.read_text() == '{"params": {}}\n'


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
