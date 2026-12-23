import logging
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

import jepalib
from jepalib.cli import build_parser, config_from_args
from jepalib.logs import SpdlogFormatter
from jepalib.training import TrainingConfig, learning_rate_at, weight_decay_at


def test_registry_lists_and_rejects() -> None:
    assert "ijepa" in jepalib.list_variants()
    with pytest.raises(ValueError, match="already registered"):
        jepalib.register(jepalib.get_recipe("ijepa"))
    with pytest.raises(ValueError, match="available: ijepa"):
        jepalib.create("unknown")


def test_learning_rate_schedule() -> None:
    def at(step: int) -> float:
        return learning_rate_at(
            step, warmup_steps=10, total_steps=110, start_lr=0.1, peak_lr=1.0, final_lr=0.01
        )

    assert at(0) == pytest.approx(0.1)
    assert at(10) == pytest.approx(1.0)
    assert at(60) == pytest.approx((1.0 + 0.01) / 2)
    assert at(110) == pytest.approx(0.01)


def test_schedules_can_be_longer_than_the_run() -> None:
    with pytest.raises(ValueError, match="schedule_scale"):
        TrainingConfig(
            experiment_name="a",
            path_to_data=Path("b"),
            working_directory=Path("c"),
            schedule_scale=0.5,
        )


def test_weight_decay_schedule() -> None:
    assert weight_decay_at(0, total_steps=10, start=0.04, final=0.4) == pytest.approx(0.04)
    assert weight_decay_at(10, total_steps=10, start=0.04, final=0.4) == pytest.approx(0.4)


def test_schedules_match_the_optimizer_state_of_released_checkpoints() -> None:
    def ijepa_lr(epoch: int) -> float:
        return learning_rate_at(
            epoch, warmup_steps=40, total_steps=300, start_lr=2e-4, peak_lr=1e-3, final_lr=1e-6
        )

    assert weight_decay_at(299, total_steps=300, start=0.04, final=0.4) == pytest.approx(
        0.3999901620426842, rel=1e-6
    )
    assert ijepa_lr(299) == pytest.approx(1.0363464855494767e-06, rel=1e-3)
    assert weight_decay_at(300, total_steps=375, start=0.04, final=0.4) == pytest.approx(
        0.36562305898749053, rel=1e-6
    )


@pytest.mark.parametrize("variant", ["ijepa", "lejepa", "vjepa"])
def test_flag_defaults_match_the_config(variant: str) -> None:
    args = build_parser().parse_args(
        [
            "train",
            variant,
            "--experiment_name",
            "a",
            "--path_to_data",
            "b",
            "--working_directory",
            "c",
        ]
    )
    recipe = jepalib.get_recipe(variant)
    config = config_from_args(TrainingConfig, args)

    assert config == TrainingConfig(
        experiment_name="a",
        path_to_data=config.path_to_data,
        working_directory=config.run_dir.parent,
        **recipe.training_defaults,
    )
    assert recipe.config_from_args(args) == recipe.config_type()


def test_flags_override_the_defaults_of_a_variant() -> None:
    required = ["--experiment_name", "a", "--path_to_data", "b", "--working_directory", "c"]
    args = build_parser().parse_args(["train", "lejepa", *required, "--learning_rate", "0.01"])
    assert args.learning_rate == 0.01
    assert args.final_weight_decay == 0.05


@pytest.mark.parametrize(("low", "high"), [(1.2, 3), (1, 2.8)])
def test_integer_search_range_rejects_fractional_bounds(low: float, high: float) -> None:
    with pytest.raises(ValueError, match="whole-number bounds"):
        jepalib.SearchRange(low=low, high=high, integer=True)


def test_integer_search_range_accepts_whole_number_bounds() -> None:
    jepalib.SearchRange(low=1, high=3.0, integer=True)


def test_log_lines_look_like_spdlog() -> None:
    record = logging.LogRecord(
        "jepalib.training.trainer", logging.INFO, "", 0, "epoch=%d", (3,), None
    )
    line = SpdlogFormatter().format(record)
    assert line.endswith("] [info] [training] epoch=3")


def test_import_leaves_logging_alone() -> None:
    code = "import logging, jepalib; assert not logging.getLogger().handlers"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_documented_methods_are_enough_for_a_model() -> None:
    class Custom(jepalib.JEPAModel):
        def forward(self, batch: Tensor) -> Tensor:
            return batch.mean()

        def encode(self, images: Tensor, num_layers: int = 1) -> Tensor:
            return images.flatten(2).mT

        def trainable_parameters(self) -> list[nn.Parameter]:
            return []

    model = Custom()
    images = torch.zeros(2, 3, 4, 4)
    assert model.max_feature_layers is None
    assert model.summarize_tokens(model.encode_tokens(images)).shape == (2, 16, 3)
