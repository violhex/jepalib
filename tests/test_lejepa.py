import json
import os
import pickle
import shutil
import socket
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from threading import Timer
from unittest.mock import Mock

import pytest
import torch
from accelerate.state import AcceleratorState, GradientState
from accelerate.utils import set_seed
from PIL import Image

import jepalib
from jepalib.evaluation.features import FeatureConfig, collect_features
from jepalib.files import claim_folder
from jepalib.nn import DropPath, TransformerConfig, build_blocks
from jepalib.training import Trainer, TrainingConfig, checkpoints, load_model, save_model
from jepalib.training.checkpoints import check_run_folder, save_run_config
from jepalib.variants.lejepa import (
    LeJEPA,
    LeJEPABatch,
    LeJEPAConfig,
    MultiCrop,
    ViewConfig,
    collate_views,
)


def make_batch(config: LeJEPAConfig, batch_size: int = 4) -> LeJEPABatch:
    views = config.views
    return LeJEPABatch(
        torch.randn(batch_size, views.num_large, 3, config.image_size, config.image_size),
        torch.randn(batch_size, views.num_small, 3, views.small_size, views.small_size),
    )


def test_views_are_collated_by_size() -> None:
    image = Image.new("RGB", (50, 40), (200, 30, 60))
    crop = MultiCrop(32, ViewConfig(num_small=3, small_size=16))
    batch = collate_views([(crop(image), 0), (crop(image), 1)])
    assert batch.large.shape == (2, 2, 3, 32, 32)
    assert batch.small is not None
    assert batch.small.shape == (2, 3, 3, 16, 16)


def test_loss_follows_algorithm_2(tiny_lejepa_config: LeJEPAConfig) -> None:
    model = LeJEPA(tiny_lejepa_config).eval()
    batch = make_batch(tiny_lejepa_config)
    embeddings = model.embed(batch)
    assert embeddings.shape == (5, 4, 8)

    target = (embeddings[0] + embeddings[1]) / 2
    prediction = torch.stack([(target - view).square().mean() for view in embeddings]).mean()
    penalty = torch.stack([model.config.sigreg(view, seed=0) for view in embeddings]).mean()
    torch.testing.assert_close(model(batch), 0.95 * prediction + 0.05 * penalty)


def test_embeddings_stay_with_their_image(tiny_lejepa_config: LeJEPAConfig) -> None:
    model = LeJEPA(tiny_lejepa_config).eval()
    batch = make_batch(tiny_lejepa_config)
    assert batch.small is not None
    single = model.embed(LeJEPABatch(batch.large[2:3], batch.small[2:3]))
    torch.testing.assert_close(model.embed(batch)[:, 2:3], single)


def test_checkpointing_gives_the_same_gradients(tiny_lejepa_config: LeJEPAConfig) -> None:
    batch = make_batch(tiny_lejepa_config)
    gradients = []
    for checkpoint_activations in (False, True):
        encoder = replace(
            tiny_lejepa_config.encoder,
            depth=3,
            drop_path=0.5,
            checkpoint_activations=checkpoint_activations,
        )
        torch.manual_seed(0)
        model = LeJEPA(replace(tiny_lejepa_config, encoder=encoder))
        model(batch).backward()
        gradients.append([param.grad for param in model.trainable_parameters()])
    torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)


def test_gradients_reach_every_trainable_parameter(tiny_lejepa_config: LeJEPAConfig) -> None:
    model = LeJEPA(tiny_lejepa_config)
    model(make_batch(tiny_lejepa_config)).backward()
    trainable = {id(p) for p in model.trainable_parameters()}
    assert trainable == {id(p) for p in model.parameters()}
    assert all(p.grad is not None for p in model.trainable_parameters() if p.requires_grad)


def test_works_without_small_crops(tiny_lejepa_config: LeJEPAConfig) -> None:
    config = replace(tiny_lejepa_config, views=ViewConfig(num_small=0, small_size=16))
    images = [(MultiCrop(32, config.views)(Image.new("RGB", (40, 40))), 0) for _ in range(4)]
    batch = collate_views(images)
    assert batch.small is None
    assert LeJEPA(config)(batch).isfinite()


def test_each_step_uses_new_directions(tiny_lejepa_config: LeJEPAConfig) -> None:
    model = LeJEPA(tiny_lejepa_config).eval()
    batch = make_batch(tiny_lejepa_config)
    first = model(batch)
    assert model(batch) == first

    metrics = model.on_step_end(step=0, total_steps=10)

    assert set(metrics) == {"prediction_loss", "sigreg", "embedding_std", "effective_rank"}
    assert model(batch) != first
    assert model.state_dict()["direction_seed"] == 1


def test_feature_layers_are_limited_before_loading(tiny_lejepa_config: LeJEPAConfig) -> None:
    depth = tiny_lejepa_config.encoder.depth
    with pytest.raises(ValueError, match=f"at most {depth} layers"):
        collect_features(
            LeJEPA(tiny_lejepa_config),
            jepalib.get_recipe("lejepa"),
            tiny_lejepa_config,
            Path("no data is read"),
            FeatureConfig(feature_layers=depth + 1),
        )


def test_new_run_keeps_the_record_of_saved_weights(
    tiny_lejepa_config: LeJEPAConfig, tmp_path: Path
) -> None:
    save_model(LeJEPA(tiny_lejepa_config), "lejepa", tiny_lejepa_config, tmp_path, "initial")
    other = replace(tiny_lejepa_config, class_token_dim=20)
    check_run_folder("lejepa", tiny_lejepa_config, tmp_path, resuming=False)
    with pytest.raises(FileExistsError, match="other settings"):
        check_run_folder("lejepa", other, tmp_path, resuming=False)
    (tmp_path / "config.json").unlink()
    with pytest.raises(FileExistsError, match="without config.json"):
        check_run_folder("lejepa", tiny_lejepa_config, tmp_path, resuming=False)


def test_run_can_resume_with_less_memory(tiny_lejepa_config: LeJEPAConfig, tmp_path: Path) -> None:
    save_model(LeJEPA(tiny_lejepa_config), "lejepa", tiny_lejepa_config, tmp_path, "checkpoint_0")
    encoder = tiny_lejepa_config.encoder
    changed = replace(encoder, checkpoint_activations=not encoder.checkpoint_activations)
    smaller = replace(tiny_lejepa_config, encoder=changed)
    check_run_folder("lejepa", smaller, tmp_path, resuming=True)
    deeper = replace(tiny_lejepa_config, encoder=replace(changed, depth=encoder.depth + 1))
    with pytest.raises(FileExistsError, match="repeat its settings"):
        check_run_folder("lejepa", deeper, tmp_path, resuming=True)


def test_run_folder_is_checked_again_before_training(
    tiny_lejepa_config: LeJEPAConfig, image_folder: Path, tmp_path: Path
) -> None:
    training_config = TrainingConfig(
        experiment_name="run",
        path_to_data=image_folder,
        working_directory=tmp_path,
        epochs=1,
        warmup_epochs=0,
        per_gpu_batch_size=4,
        num_workers=0,
    )
    trainer = Trainer(jepalib.get_recipe("lejepa"), tiny_lejepa_config, training_config)
    other = replace(tiny_lejepa_config, class_token_dim=20)
    run_dir = tmp_path / "run"
    save_model(LeJEPA(other), "lejepa", other, run_dir, "initial")
    saved = (run_dir / "config.json").read_text()
    with pytest.raises(FileExistsError, match="other settings"):
        trainer.fit()
    assert (run_dir / "config.json").read_text() == saved


def test_only_one_program_uses_a_run_folder(
    tiny_lejepa_config: LeJEPAConfig, image_folder: Path, tmp_path: Path
) -> None:
    training_config = TrainingConfig(
        experiment_name="run",
        path_to_data=image_folder,
        working_directory=tmp_path,
        epochs=1,
        warmup_epochs=0,
        per_gpu_batch_size=4,
        num_workers=0,
    )
    trainer = Trainer(jepalib.get_recipe("lejepa"), tiny_lejepa_config, training_config)
    model = LeJEPA(tiny_lejepa_config)
    run_dir = tmp_path / "run"
    hold = "import sys, pathlib, jepalib.files as f\n"
    hold += "with f.claim_folder(pathlib.Path(sys.argv[1])): print('held', flush=True); input()"
    command = [sys.executable, "-c", hold, str(run_dir)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as other:
        assert other.stdout is not None
        assert other.stdout.readline().strip() == b"held"
        with pytest.raises(FileExistsError, match="in use"):
            trainer.fit()
        with pytest.raises(FileExistsError, match="in use"):
            save_model(model, "lejepa", tiny_lejepa_config, run_dir, "initial")
        other.kill()
    assert not (run_dir / "config.json").exists()
    trainer.fit()
    with pytest.raises(FileExistsError, match="already holds a run"):
        save_model(model, "lejepa", tiny_lejepa_config, run_dir, "initial")


FAILING_CHECK = "def fail(*_, **__): raise FileExistsError('refused')\n"
FAILING_CHECK += "if os.environ['RANK'] == '0': trainer_module.{} = fail\n"
ANY_TRACKER = "trainer_module.Trainer._trackers = lambda _: ['tensorboard']\n"


@pytest.mark.parametrize(
    ("in_use", "setup"),
    [
        (True, ""),
        (False, FAILING_CHECK.format("check_run_folder")),
        (False, FAILING_CHECK.format("save_run_config")),
        (False, FAILING_CHECK.format("Trainer._init_trackers") + ANY_TRACKER),
    ],
    ids=["in_use", "check", "save", "trackers"],
)
def test_every_process_learns_that_the_main_one_failed(
    tiny_lejepa_config: LeJEPAConfig, image_folder: Path, tmp_path: Path, in_use: bool, setup: str
) -> None:
    training_config = TrainingConfig(
        experiment_name="run",
        path_to_data=image_folder,
        working_directory=tmp_path,
        epochs=1,
        warmup_epochs=0,
        per_gpu_batch_size=2,
        num_workers=0,
    )
    configs = tmp_path / "configs"
    configs.write_bytes(pickle.dumps((tiny_lejepa_config, training_config)))
    train = "import os, pathlib, pickle, sys, jepalib, jepalib.training as t\n"
    train += "from jepalib.training import trainer as trainer_module\n" + setup
    train += "configs = pickle.loads(pathlib.Path(sys.argv[1]).read_bytes())\n"
    train += "try: t.Trainer(jepalib.get_recipe('lejepa'), *configs).fit()\n"
    train += "except FileExistsError as error: print('refused', error, flush=True); input()"
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = str(server.getsockname()[1])
    shared = {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": port, "ACCELERATE_USE_CPU": "true"}
    with claim_folder(tmp_path / "run") if in_use else nullcontext():
        ranks = [
            subprocess.Popen(
                [sys.executable, "-c", train, str(configs)],
                env=os.environ | shared | {"WORLD_SIZE": "2", "RANK": rank, "LOCAL_RANK": rank},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            for rank in ("0", "1")
        ]
        watchdog = Timer(90, lambda: [rank.kill() for rank in ranks])
        watchdog.start()
        try:
            answers = [rank.stdout.readline() for rank in ranks if rank.stdout is not None]
        finally:
            watchdog.cancel()
            for rank in ranks:
                rank.kill()
                rank.communicate()
    assert [answer.split()[:1] for answer in answers] == [["refused"], ["refused"]]


def test_name_of_unfinished_exports_is_refused(
    tiny_lejepa_config: LeJEPAConfig, tmp_path: Path
) -> None:
    model = LeJEPA(tiny_lejepa_config)
    with pytest.raises(ValueError, match=r"must not end in \.part"):
        save_model(model, "lejepa", tiny_lejepa_config, tmp_path / "run", "initial.part")
    assert not (tmp_path / "run").exists()


def test_earlier_checkpoint_named_like_an_export_is_kept(
    tiny_lejepa_config: LeJEPAConfig, tmp_path: Path
) -> None:
    model = LeJEPA(tiny_lejepa_config)
    checkpoint = save_model(model, "lejepa", tiny_lejepa_config, tmp_path, "initial")
    checkpoint = checkpoint.rename(tmp_path / "initial.part")
    weights = (checkpoint / "model.safetensors").read_bytes()
    with pytest.raises(FileExistsError, match="already holds a run"):
        save_model(LeJEPA(tiny_lejepa_config), "lejepa", tiny_lejepa_config, tmp_path, "initial")
    assert (checkpoint / "model.safetensors").read_bytes() == weights
    load_model(checkpoint)


def test_saved_configuration_keeps_lists_and_tuples_apart() -> None:
    @dataclass(frozen=True)
    class Widths:
        exact: list[int]
        fixed: tuple[int, ...]

    config = Widths(exact=[1, 2], fixed=(3, 4))
    record = json.loads(json.dumps(asdict(config)))
    assert checkpoints._build_dataclass(Widths, record) == config


def test_interrupted_export_can_be_repeated(
    tiny_lejepa_config: LeJEPAConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = LeJEPA(tiny_lejepa_config)
    for step in ("replace_text", "save_file"):
        with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
            patch.setattr(checkpoints, step, Mock(side_effect=KeyboardInterrupt))
            save_model(model, "lejepa", tiny_lejepa_config, tmp_path, "checkpoint_0")
    load_model(save_model(model, "lejepa", tiny_lejepa_config, tmp_path, "checkpoint_0"))


def test_weights_of_an_earlier_interrupted_export_are_set_aside(
    tiny_lejepa_config: LeJEPAConfig, tmp_path: Path
) -> None:
    earlier_model, model = LeJEPA(tiny_lejepa_config), LeJEPA(tiny_lejepa_config)
    checkpoint = save_model(earlier_model, "lejepa", tiny_lejepa_config, tmp_path, "official")
    weights = (checkpoint / "model.safetensors").read_bytes()
    (tmp_path / "config.json").unlink()
    with pytest.raises(FileExistsError, match="already holds a run"):
        save_model(model, "lejepa", tiny_lejepa_config, tmp_path, "other")
    load_model(save_model(model, "lejepa", tiny_lejepa_config, tmp_path, "official"))
    [earlier] = tmp_path.glob("official.*.part")
    assert (earlier / "model.safetensors").read_bytes() == weights
    assert (checkpoint / "model.safetensors").read_bytes() != weights

    (tmp_path / "config.json").unlink()
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "model.safetensors").touch()
    with pytest.raises(FileExistsError, match="already holds a run"):
        save_model(model, "lejepa", tiny_lejepa_config, tmp_path, "official")
    assert (checkpoint / "model.safetensors").is_file()
    shutil.rmtree(tmp_path / "other")

    (tmp_path / "official" / "optimizer.bin").touch()
    with pytest.raises(FileExistsError, match="already holds a run"):
        save_model(model, "lejepa", tiny_lejepa_config, tmp_path, "official")


def test_folder_of_an_unknown_variant_is_refused(
    tiny_lejepa_config: LeJEPAConfig, tmp_path: Path
) -> None:
    save_model(LeJEPA(tiny_lejepa_config), "mine", tiny_lejepa_config, tmp_path, "initial")
    check_run_folder("mine", tiny_lejepa_config, tmp_path, resuming=False)
    with pytest.raises(FileExistsError, match="other settings"):
        check_run_folder("lejepa", tiny_lejepa_config, tmp_path, resuming=False)


def test_untrained_baseline_is_the_start_of_the_run(
    tiny_lejepa_config: LeJEPAConfig, image_folder: Path, tmp_path: Path
) -> None:
    config = replace(tiny_lejepa_config, class_token_dim=20)
    training_config = TrainingConfig(
        experiment_name="run",
        path_to_data=image_folder,
        working_directory=tmp_path,
        epochs=1,
        warmup_epochs=0,
        per_gpu_batch_size=4,
        num_workers=0,
        seed=3,
    )
    trainer = Trainer(jepalib.get_recipe("lejepa"), config, training_config)
    set_seed(3)
    untrained = jepalib.get_recipe("lejepa").build_model(config).state_dict()
    for name, value in trainer.model.state_dict().items():
        assert torch.equal(value.cpu(), untrained[name]), name


def test_interrupted_record_keeps_the_earlier_one(
    tiny_lejepa_config: LeJEPAConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    training_config = TrainingConfig(
        experiment_name="run", path_to_data=tmp_path, working_directory=tmp_path
    )
    save_run_config("lejepa", tiny_lejepa_config, training_config)
    saved = (tmp_path / "run" / "config.json").read_text()
    write = Path.write_text

    def break_off(path: Path, text: str, encoding: str) -> int:
        write(path, text[:1], encoding)
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", break_off)
    with pytest.raises(OSError, match="disk full"):
        save_run_config("lejepa", tiny_lejepa_config, training_config)
    assert [path.read_text() for path in (tmp_path / "run").iterdir()] == [saved]


def test_attentive_probe_reads_the_patches_behind_a_class_token(
    tiny_lejepa_config: LeJEPAConfig, image_folder: Path
) -> None:
    config = replace(tiny_lejepa_config, class_token_dim=20)
    recipe = jepalib.get_recipe("lejepa")
    model = LeJEPA(config).eval()
    kept = collect_features(model, recipe, config, image_folder, keep_tokens=True)
    plain = collect_features(model, recipe, config, image_folder)
    torch.testing.assert_close(kept.train_features, plain.train_features)
    assert kept.train_features.shape[1] == 20
    assert kept.train_tokens is not None
    samples = recipe.build_eval_dataset(config, image_folder, "train").samples
    first, _ = samples[0]
    with torch.no_grad():
        expected = model.encoder(first[None])
    assert expected.shape == (1, 1 + 64, 16)
    torch.testing.assert_close(kept.train_tokens[:1], expected.half())

    with pytest.raises(ValueError, match="feature_layers=2"):
        collect_features(
            model, recipe, config, Path("no data is read"), FeatureConfig(feature_layers=2)
        )


def test_encode_returns_one_token_per_patch(tiny_lejepa_config: LeJEPAConfig) -> None:
    assert LeJEPA(tiny_lejepa_config).encode(torch.randn(2, 3, 32, 32)).shape == (2, 64, 16)


def test_class_token_replaces_the_patch_average(tiny_lejepa_config: LeJEPAConfig) -> None:
    config = replace(tiny_lejepa_config, class_token_dim=20)
    model = LeJEPA(config).eval()
    batch = make_batch(config)
    images = batch.large[:, 0]
    tokens = model.encoder(images)
    assert model.class_head is not None
    class_features = model.class_head(tokens[:, :1])
    assert class_features.shape == (4, 1, 20)
    torch.testing.assert_close(model.encode(images), class_features)
    patch_features = model.class_head(tokens[:, 1:].mean(1, keepdim=True))
    assert not torch.allclose(class_features, patch_features)
    model(batch).backward()
    parameters = dict(model.named_parameters())
    assert {id(p) for p in parameters.values()} == {id(p) for p in model.trainable_parameters()}
    assert [name for name, p in parameters.items() if p.grad is None] == []
    with pytest.raises(ValueError, match="last layer"):
        model.encode(batch.large[:, 0], num_layers=2)


def test_class_token_model_survives_saving(
    tiny_lejepa_config: LeJEPAConfig, tmp_path: Path
) -> None:
    views = replace(
        tiny_lejepa_config.views,
        color_jitter=(0.8, 0.8, 0.8, 0.2),
        blur_kernel_size=7,
        solarize_probability=0.1,
    )
    config = replace(tiny_lejepa_config, class_token_dim=20, views=views)
    model = LeJEPA(config).eval()
    save_model(model, "lejepa", config, tmp_path, "initial")
    loaded = load_model(tmp_path / "initial").eval()
    assert isinstance(loaded, LeJEPA)
    assert loaded.config == config
    images = torch.randn(2, 3, config.image_size, config.image_size)
    torch.testing.assert_close(loaded.encode(images), model.encode(images))


def test_training_can_resume(
    tiny_lejepa_config: LeJEPAConfig, image_folder: Path, tmp_path: Path
) -> None:
    def run(
        name: str, resume: str | None = None, config: LeJEPAConfig = tiny_lejepa_config
    ) -> LeJEPA:
        AcceleratorState._reset_state(True)
        GradientState._reset_state()
        training_config = TrainingConfig(
            experiment_name=name,
            path_to_data=image_folder,
            working_directory=tmp_path,
            epochs=3,
            warmup_epochs=0,
            per_gpu_batch_size=4,
            save_checkpoint_interval=1,
            resume_from_checkpoint=resume,
            num_workers=0,
            seed=0,
        )
        model = jepalib.train(jepalib.get_recipe("lejepa"), config, training_config)
        assert isinstance(model, LeJEPA)
        return model.cpu()

    trained = run("run")
    assert trained.direction_seed == 6
    resumed = run("run", resume="checkpoint_1")
    assert resumed.direction_seed == 6
    for name, value in trained.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[name], value, msg=name)

    with pytest.raises(FileExistsError, match="repeat its settings"):
        run("run", resume="checkpoint_1", config=replace(tiny_lejepa_config, class_token_dim=20))
    with pytest.raises(FileExistsError, match="repeat its settings"):
        run("run", resume="checkpoint_1", config=replace(tiny_lejepa_config, sigreg_weight=0.3))
    with pytest.raises(FileExistsError, match="choose another"):
        run("run", config=replace(tiny_lejepa_config, class_token_dim=20))
    loaded = load_model(tmp_path / "run" / "checkpoint_2")
    images = torch.randn(1, 3, 32, 32)
    assert loaded.config == tiny_lejepa_config
    torch.testing.assert_close(loaded.encode(images), resumed.eval().encode(images))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"views": ViewConfig(small_size=98)}, "small_size"),
        ({"image_size": 100}, "image_size"),
        ({"sigreg_weight": 1.5}, "sigreg_weight"),
        ({"class_token_dim": 0}, "class_token_dim"),
    ],
)
def test_invalid_config_raises(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        jepalib.create("lejepa", **changes)


def test_views_need_a_target_and_something_to_compare() -> None:
    with pytest.raises(ValueError, match="large crop"):
        ViewConfig(num_large=0)
    with pytest.raises(ValueError, match="two crops"):
        ViewConfig(num_large=1, num_small=0)


def test_stochastic_depth_only_acts_in_training() -> None:
    torch.manual_seed(0)
    layer = DropPath(0.25)
    residual = torch.ones(4000, 2, 3)
    assert torch.equal(layer.eval()(residual), residual)

    dropped = layer.train()(residual)
    assert dropped.unique().tolist() == pytest.approx([0.0, 1 / 0.75])
    assert torch.equal(dropped, dropped[:, :1, :1].expand_as(dropped))
    assert dropped.mean().item() == pytest.approx(1.0, abs=0.03)

    blocks = build_blocks(TransformerConfig(embed_dim=8, depth=3, num_heads=2, drop_path=0.1))
    rates = [layer.p for layer in blocks.modules() if isinstance(layer, DropPath)]
    assert rates == pytest.approx([0.0, 0.05, 0.1])
