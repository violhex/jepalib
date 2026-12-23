import shutil
import tarfile
from pathlib import Path

import moving_squares
import pytest
import torch
from accelerate.state import AcceleratorState, GradientState

from jepalib.nn import TransformerConfig
from jepalib.training import EpochResult, TrainingConfig, load_model, train
from jepalib.variants.vjepa import VJEPA, VJEPAConfig

MODEL = VJEPAConfig(
    image_size=16,
    patch_size=4,
    num_frames=4,
    encoder=TransformerConfig(embed_dim=24, depth=1, num_heads=2),
    predictor=TransformerConfig(embed_dim=24, depth=1, num_heads=2),
)


class Interrupted(Exception):
    pass


def make_config(working_directory: Path) -> TrainingConfig:
    AcceleratorState._reset_state(True)
    GradientState._reset_state()
    return TrainingConfig(
        experiment_name="vjepa_0",
        path_to_data=working_directory,
        working_directory=working_directory,
        epochs=4,
        warmup_epochs=1,
        per_gpu_batch_size=2,
        save_checkpoint_interval=1,
        num_workers=0,
        seed=0,
    )


@pytest.mark.parametrize("cut_off", [False, True])
def test_interrupted_run_matches_an_uninterrupted_one(tmp_path: Path, cut_off: bool) -> None:
    recipe = moving_squares.MovingSquaresRecipe(clips_per_epoch=4)
    expected = train(recipe, MODEL, make_config(tmp_path / "whole"))

    archives = tmp_path / "archives"
    config = make_config(tmp_path / "first")

    def interrupt(result: EpochResult) -> None:
        moving_squares.archive_checkpoint(archives, config, result.epoch)
        if result.epoch == 2:
            raise Interrupted

    with pytest.raises(Interrupted):
        train(recipe, MODEL, config, interrupt)
    assert not (config.run_dir / "checkpoint_1").exists()

    if cut_off:
        newest = moving_squares.archive_path(archives, 2)
        newest.write_bytes(newest.read_bytes()[: newest.stat().st_size // 2])

    config = make_config(tmp_path / "second")
    restored = moving_squares.restore_checkpoint(archives, config)
    assert restored == ("checkpoint_1" if cut_off else "checkpoint_2")

    resumed = moving_squares.train_resumable(archives, recipe, MODEL, config)
    assert isinstance(expected, VJEPA)
    for name, value in expected.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[name], value, rtol=0, atol=0, msg=name)


def test_archives_of_other_runs_are_ignored(tmp_path: Path) -> None:
    path = moving_squares.archive_path(tmp_path, 0)
    config = make_config(tmp_path / "run")
    config.run_dir.mkdir(parents=True)
    with tarfile.open(path, "w") as archive:
        archive.add(config.run_dir, arcname="vjepa_1/checkpoint_0")
        archive.add(config.run_dir, arcname="vjepa_1/config.json")
    assert moving_squares.restore_checkpoint(tmp_path, config) is None


@pytest.mark.parametrize("missing", ["config.json", "checkpoint", None])
def test_interrupted_export_is_repeated(tmp_path: Path, missing: str | None) -> None:
    name = moving_squares.checkpoint_name(moving_squares.NUM_EPOCHS - 1)
    old, new = VJEPA(MODEL), VJEPA(MODEL)
    moving_squares.export_model(old, "vjepa", tmp_path)
    if missing == "config.json":
        (tmp_path / missing).unlink()
    elif missing == "checkpoint":
        shutil.rmtree(tmp_path / name)

    moving_squares.export_model(new, "vjepa", tmp_path)
    kept = load_model(tmp_path / name).state_dict()
    for key, value in (new if missing else old).state_dict().items():
        assert torch.equal(kept[key], value)
