import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image
from torch import Tensor, nn

import jepalib
from jepalib.benchmark import (
    PROTOCOLS,
    PreflightError,
    Protocol,
    Scores,
    SeedResult,
    compare,
    find_results,
    run_benchmark,
    run_preflight,
)
from jepalib.benchmark.preflight import check_attention
from jepalib.benchmark.runner import _digest_settings, _last_checkpoint, _settings, measure_cost
from jepalib.cli import build_parser, main
from jepalib.data.prepare import identify_images, prepare_images
from jepalib.evaluation import AttentiveProbeConfig, KNNConfig, LinearProbeConfig, score_attentive
from jepalib.nn import EMATarget, TransformerConfig
from jepalib.training import TrainingConfig
from jepalib.variants.ijepa import IJEPA, IJEPABatch, IJEPAConfig
from jepalib.variants.lejepa import LeJEPA, LeJEPAConfig, ViewConfig
from jepalib.variants.vjepa import VJEPAConfig


def make_batches(config: IJEPAConfig, count: int = 2) -> list[IJEPABatch]:
    recipe = jepalib.get_recipe("ijepa")
    torch.manual_seed(0)
    collate = recipe.build_collate(config)
    return [
        collate([(torch.randn(3, 32, 32), 0) for _ in range(4)])  # type: ignore[misc]
        for _ in range(count)
    ]


def discard_block_outputs(model: IJEPA) -> None:
    for encoder in (model.context_encoder, model.target_encoder):
        for block in encoder.blocks:
            block.register_forward_hook(lambda module, args, output: args[0])


def forget_target_update(model: IJEPA) -> None:
    model.config = replace(model.config, target=EMATarget(start=1.0, end=1.0))


def detach_predictions(model: IJEPA) -> None:
    model.context_encoder.register_forward_hook(lambda module, args, output: output.detach())


def divide_by_zero(model: IJEPA) -> None:
    model.distance = lambda predictions, targets: predictions.sum() / 0


@pytest.mark.parametrize("streaming", [False, True])
def test_preflight_passes_and_measures_cost(tiny_config: IJEPAConfig, streaming: bool) -> None:
    torch.manual_seed(0)
    model = IJEPA(tiny_config)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    batches = make_batches(tiny_config)
    if streaming:
        flops = run_preflight(model, iter(batches), batch_size=4, image_size=32, steps=2)
    else:
        flops = run_preflight(model, batches, batch_size=4, image_size=32)
    assert flops > 0
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("plant", "message"),
    [
        (discard_block_outputs, "attention blocks have no effect"),
        (forget_target_update, "does not change the encoder"),
        (detach_predictions, "get no gradient"),
        (divide_by_zero, "loss is"),
    ],
)
def test_preflight_catches_planted_bugs(
    tiny_config: IJEPAConfig, plant: Callable[[IJEPA], None], message: str
) -> None:
    torch.manual_seed(0)
    model = IJEPA(tiny_config)
    plant(model)
    with pytest.raises(PreflightError, match=message):
        run_preflight(model, make_batches(tiny_config), batch_size=4, image_size=32)


def test_patches_are_checked_behind_a_class_token(tiny_lejepa_config: LeJEPAConfig) -> None:
    torch.manual_seed(0)
    model = LeJEPA(replace(tiny_lejepa_config, class_token_dim=20))
    images = torch.randn(4, 3, 32, 32)
    check_attention(model, images)

    def keep_patches(module: nn.Module, args: tuple[Tensor, ...], output: Tensor) -> Tensor:
        return torch.cat([output[:, :1], args[0][:, 1:]], dim=1)

    for block in model.encoder.blocks:
        block.register_forward_hook(keep_patches)
    with pytest.raises(PreflightError, match="attention blocks have no effect"):
        check_attention(model, images)


def make_tokens(count: int, seed: int) -> tuple[Tensor, Tensor]:
    """The class is the sign of one marked token, and its opposite sits in another token."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.randint(2, (count,), generator=generator)
    tokens = 0.1 * torch.randn(count, 8, 16, generator=generator)
    position = torch.randint(4, (count,), generator=generator)
    rows = torch.arange(count)
    sign = 2.0 * labels - 1
    tokens[rows, position, 0] += 3
    tokens[rows, position, 1] += sign
    tokens[rows, position + 4, 1] -= sign
    return tokens, labels


def test_attentive_probe_reads_what_the_mean_hides() -> None:
    train, train_labels = make_tokens(2000, seed=0)
    val, val_labels = make_tokens(200, seed=1)
    state = torch.get_rng_state()
    result = score_attentive(train.half(), train_labels, val.half(), val_labels)

    assert torch.equal(torch.get_rng_state(), state)
    assert result.top1 > 0.95
    linear = jepalib.evaluation.score_linear(train.mean(1), train_labels, val.mean(1), val_labels)
    assert linear.top1 < 0.65
    assert score_attentive(train.half(), train_labels, val.half(), val_labels) == result


def test_attentive_probe_learns_nothing_from_random_labels() -> None:
    train, labels = make_tokens(2000, seed=0)
    val, val_labels = make_tokens(400, seed=1)
    shuffled = labels[torch.randperm(2000, generator=torch.Generator().manual_seed(3))]
    assert 0.35 < score_attentive(train, shuffled, val, val_labels).top1 < 0.65


@pytest.fixture
def source(tmp_path: Path) -> Path:
    generator = torch.Generator().manual_seed(0)
    root = tmp_path / "source"
    for split, count in (("train", 12), ("val", 4)):
        for label in range(2):
            folder = root / split / f"class_{label}"
            folder.mkdir(parents=True)
            for index in range(count):
                pixels = torch.randint(0, 100, (40, 40, 3), generator=generator, dtype=torch.uint8)
                pixels[..., label] += 150
                Image.fromarray(pixels.numpy()).save(folder / f"{index}.png")
    return root


def names(root: Path, split: str) -> set[str]:
    return {path.name for path in (root / split).rglob("*.png")}


def test_prepare_makes_disjoint_reproducible_splits(source: Path, tmp_path: Path) -> None:
    leaked = (source / "val" / "class_0" / "0.png").read_bytes()
    (source / "train" / "class_1" / "leak.png").write_bytes(leaked)
    repeated = (source / "train" / "class_0" / "0.png").read_bytes()
    (source / "train" / "class_0" / "again.png").write_bytes(repeated)

    dataset = prepare_images(source, tmp_path / "a", dev_images_per_class=3)
    assert dataset.num_images == {"train": 18, "dev": 6, "val": 8}
    splits = [names(tmp_path / "a", split) for split in ("train", "dev", "val")]
    assert not (splits[0] & splits[1] or splits[0] & splits[2] or splits[1] & splits[2])

    assert prepare_images(source, tmp_path / "b", dev_images_per_class=3) == dataset
    next((tmp_path / "b" / "train" / "class_0").iterdir()).unlink()
    assert identify_images(tmp_path / "b").fingerprint != dataset.fingerprint
    with pytest.raises(FileExistsError):
        prepare_images(source, tmp_path / "a")


def test_prepare_reads_parquet_like_folders(source: Path, tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    data = tmp_path / "hub" / "data"
    data.mkdir(parents=True)
    for split, name in (("train", "train"), ("val", "validation")):
        rows = [
            {"image": {"bytes": path.read_bytes(), "path": None}, "label": label}
            for label in range(2)
            for path in sorted((source / split / f"class_{label}").iterdir())
        ]
        pq.write_table(pa.Table.from_pylist(rows), data / f"{name}-00000-of-00001.parquet")

    from_parquet = prepare_images(tmp_path / "hub", tmp_path / "a", dev_images_per_class=3)
    from_folders = prepare_images(source, tmp_path / "b", dev_images_per_class=3)
    assert from_parquet.num_images == from_folders.num_images
    for split in ("train", "dev", "val"):
        assert names(tmp_path / "a", split) == names(tmp_path / "b", split)


def test_prepare_cuts_classes_out_of_official_imagenet_files(source: Path, tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    data = tmp_path / "hub" / "data"
    data.mkdir(parents=True)
    synsets = ["n01440764", "n01443537"]
    for split, file in (("train", "train"), ("val", "validation"), ("val", "test")):
        rows = [
            {
                "image": {
                    "bytes": path.read_bytes(),
                    "path": f"{path.stem}_{synsets[label]}.JPEG" if file != "test" else "t_1.JPEG",
                },
                "label": label if file != "test" else -1,
            }
            for label in range(2)
            for path in sorted((source / split / f"class_{label}").iterdir())
        ]
        pq.write_table(pa.Table.from_pylist(rows), data / f"{file}-00000-of-00001.parquet")

    everything = prepare_images(tmp_path / "hub", tmp_path / "all", dev_images_per_class=3)
    assert everything.num_images == {"train": 18, "dev": 6, "val": 8}

    classes = tmp_path / "classes.txt"
    classes.write_text("n01443537\n")
    command = ["prepare", str(tmp_path / "hub"), "--output", str(tmp_path / "one")]
    main([*command, "--classes", str(classes), "--dev_images_per_class", "3"])
    logging.getLogger("jepalib").handlers.clear()
    assert identify_images(tmp_path / "one").num_classes == 1
    assert names(tmp_path / "one", "val") == {
        path.name for path in (tmp_path / "all" / "val" / "n01443537").iterdir()
    }

    with pytest.raises(ValueError, match="requested classes have no val images, such as n09999999"):
        prepare_images(tmp_path / "hub", tmp_path / "none", classes=["n01443537", "n09999999"])


TINY = Protocol(
    name="tiny",
    summary="",
    num_classes=2,
    image_size=32,
    patch_size=4,
    encoder=TransformerConfig(embed_dim=16, depth=1, num_heads=2),
    training_flops=3e8,
    seeds=(0, 1),
    knn=KNNConfig(train_images_per_class=9, val_images_per_class=4, k=3),
    linear=LinearProbeConfig(penalty=0.01),
    attentive=AttentiveProbeConfig(probe_lr=1e-3, probe_epochs=2),
)


@pytest.fixture
def benchmark_config(source: Path, tmp_path: Path) -> TrainingConfig:
    prepare_images(source, tmp_path / "data", dev_images_per_class=3)
    return TrainingConfig(
        experiment_name="ijepa",
        path_to_data=tmp_path / "data",
        working_directory=tmp_path / "work",
        per_gpu_batch_size=4,
        num_workers=0,
    )


@pytest.mark.parametrize(
    ("batch_size", "num_images", "expected_steps"),
    [
        (150, 4500, 28),  # Round up to reach the target number of images.
        (150, 499, 3),  # Use all full batches of a small dataset.
        (4096, 12288, 2),  # Keep two steps even when one batch meets the image target.
        (150, 299, None),  # A partial second batch is not enough.
    ],
)
def test_cost_uses_full_microbatches_up_to_the_sampling_budget(
    tiny_config: IJEPAConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
    num_images: int,
    expected_steps: int | None,
) -> None:
    recipe = jepalib.get_recipe("ijepa")
    config = TrainingConfig(
        experiment_name="cost",
        path_to_data=tmp_path,
        working_directory=tmp_path,
        per_gpu_batch_size=batch_size * 4,
        gradient_accumulation_steps=4,
        num_workers=0,
    )
    monkeypatch.setattr(recipe, "build_dataset", lambda config, root: range(num_images))
    monkeypatch.setattr(recipe, "build_collate", lambda config: torch.tensor)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def preflight(
        model: IJEPA, batches: Iterable[Tensor], images: int, size: int, steps: int
    ) -> float:
        assert expected_steps is not None, "preflight ran without two full batches"
        assert (images, size, steps) == (batch_size, tiny_config.image_size, expected_steps)
        assert [len(batch) for batch in batches] == [batch_size] * expected_steps
        return 123.0

    monkeypatch.setattr("jepalib.benchmark.runner.run_preflight", preflight)
    if expected_steps is None:
        with pytest.raises(ValueError, match="fewer than 2 batches"):
            measure_cost(recipe, tiny_config, config)
    else:
        assert measure_cost(recipe, tiny_config, config) == 123.0


@pytest.mark.parametrize("missing", ["model.safetensors", "optimizer.bin", "random_states_0.pkl"])
def test_checkpoint_selection_requires_all_resume_files(tmp_path: Path, missing: str) -> None:
    files = {"model.safetensors", "optimizer.bin", "random_states_0.pkl"}
    for epoch in (9, 10, 11):
        folder = tmp_path / f"checkpoint_{epoch}"
        folder.mkdir()
        for name in files - ({missing} if epoch == 11 else set()):
            (folder / name).touch()

    assert _last_checkpoint(tmp_path) == "checkpoint_10"


def test_benchmark_spends_the_budget_and_continues(
    tiny_config: IJEPAConfig,
    benchmark_config: TrainingConfig,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    recipe = jepalib.get_recipe("ijepa")
    first = run_benchmark(recipe, tiny_config, benchmark_config, TINY, [0])
    assert [result.seed for result in first] == [0]
    assert first[0].planned_seeds == (0, 1)
    results = run_benchmark(recipe, tiny_config, benchmark_config, TINY)
    assert results[0] == first[0]
    for seeds in ([0, 0], [7]):
        with pytest.raises(ValueError, match="seeds must be different ones"):
            run_benchmark(recipe, tiny_config, benchmark_config, TINY, seeds)

    plan = json.loads((benchmark_config.run_dir / "plan.json").read_text())
    per_epoch = plan["flops_per_image"] * 18
    assert [result.seed for result in results] == [0, 1]
    for result in results:
        assert result.epochs * per_epoch == result.training_flops <= TINY.training_flops
        assert (result.epochs + 1) * per_epoch > TINY.training_flops
        assert result.trained != result.untrained

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("a finished seed was trained again")

    monkeypatch.setattr("jepalib.benchmark.runner.train", fail)
    assert run_benchmark(recipe, tiny_config, benchmark_config, TINY) == results
    assert find_results([benchmark_config.working_directory]) == results
    assert "to load its model" not in caplog.text
    last = benchmark_config.run_dir / "seed_0" / f"checkpoint_{plan['epochs'] - 1}"
    (last / "model.safetensors").unlink()
    assert run_benchmark(recipe, tiny_config, benchmark_config, TINY) == results
    assert caplog.text.count("to load its model") == 1

    more_workers = replace(benchmark_config, num_workers=benchmark_config.num_workers + 1)
    assert run_benchmark(recipe, tiny_config, more_workers, TINY) == results
    assert "batches will differ" in caplog.text

    path = benchmark_config.run_dir / "seed_1" / "result.json"
    record = json.loads(path.read_text())
    del record["settings_digest"], record["planned_seeds"]
    record["run_name"] = "earlier"
    path.write_text(json.dumps(record))
    assert run_benchmark(recipe, tiny_config, benchmark_config, TINY, [0]) == results[:1]
    assert find_results([benchmark_config.working_directory]) == results
    longer = replace(TINY, seeds=(0, 1, 2))
    extended = run_benchmark(recipe, tiny_config, benchmark_config, longer, [0, 1])
    assert [result.planned_seeds for result in extended] == [(0, 1, 2)] * 2
    path.unlink()
    partial = path.parent / "checkpoint_999"
    partial.mkdir()
    (partial / "random_states_0.pkl").touch()
    monkeypatch.undo()
    repeated = run_benchmark(recipe, tiny_config, benchmark_config, TINY)
    assert repeated[1].trained == results[1].trained
    assert repeated[1].training_seconds is None

    with pytest.raises(ValueError, match="other settings"):
        run_benchmark(recipe, tiny_config, replace(benchmark_config, learning_rate=1.0), TINY)
    (benchmark_config.run_dir / "plan.json").unlink()
    with pytest.raises(ValueError, match="without their plan"):
        run_benchmark(recipe, tiny_config, benchmark_config, TINY)


def test_settings_added_later_keep_the_hash_of_older_runs(tmp_path: Path) -> None:
    training = TrainingConfig(
        experiment_name="a", path_to_data=tmp_path, working_directory=tmp_path
    )
    hash_before_the_class_token = "3e71de700e1d"
    assert _digest_settings("lejepa", LeJEPAConfig(), training) == hash_before_the_class_token
    for changed in (
        LeJEPAConfig(class_token_dim=20),
        LeJEPAConfig(views=ViewConfig(solarize_probability=0.1)),
    ):
        assert _digest_settings("lejepa", changed, training) != hash_before_the_class_token


def test_settings_in_containers_keep_their_hash() -> None:
    @dataclass(frozen=True)
    class Stages:
        listed: list[KNNConfig]
        named: dict[str, tuple[KNNConfig, ...]]

    config = Stages(listed=[KNNConfig()], named={"first": (KNNConfig(k=3),)})
    assert json.dumps(_settings(config)) == json.dumps(asdict(config))


def test_benchmark_rejects_what_does_not_fit(
    tiny_config: IJEPAConfig, tiny_vjepa_config: VJEPAConfig, benchmark_config: TrainingConfig
) -> None:
    recipe = jepalib.get_recipe("ijepa")
    wider = replace(tiny_config, encoder=TransformerConfig(embed_dim=32, depth=1, num_heads=2))
    with pytest.raises(ValueError, match="fixes embed_dim"):
        run_benchmark(recipe, wider, benchmark_config, TINY)
    with pytest.raises(ValueError, match="video"):
        run_benchmark(jepalib.get_recipe("vjepa"), tiny_vjepa_config, benchmark_config, TINY)
    with pytest.raises(ValueError, match="needs 100 classes"):
        run_benchmark(recipe, tiny_config, benchmark_config, replace(TINY, num_classes=100))
    with pytest.raises(ValueError, match="less than one epoch"):
        run_benchmark(recipe, tiny_config, benchmark_config, replace(TINY, training_flops=1.0))

    next((benchmark_config.path_to_data / "val" / "class_0").iterdir()).unlink()
    with pytest.raises(ValueError, match="changed"):
        run_benchmark(recipe, tiny_config, benchmark_config, TINY)


def make_result(seed: int, trained: float, **changes: Any) -> SeedResult:
    def scores(value: float) -> Scores:
        return Scores(
            knn_top1=value,
            linear_top1=value,
            attentive_top1=value,
            embedding_std=1.0,
            effective_rank=9.0,
        )

    result = SeedResult(
        variant="ijepa",
        run_name="a",
        seed=seed,
        protocol="tiny",
        protocol_digest="p",
        dataset_fingerprint="d",
        epochs=3,
        training_flops=1.0,
        training_seconds=1.0,
        final_loss=0.1,
        untrained=scores(0.2),
        trained=scores(trained),
        code_digest="c",
        versions={},
        settings_digest="s",
        planned_seeds=(0, 1),
    )
    return replace(result, **changes)


def test_compare_marks_runs_that_did_not_learn() -> None:
    table = compare([make_result(0, 0.3), make_result(1, 0.5)])
    assert "| 40.0 ± 14.1% |" in table
    assert table.endswith("| yes |")
    assert "code of jepalib changed" in compare(
        [make_result(0, 0.3), make_result(1, 0.5, code_digest="other")]
    )
    assert "no (k-NN, linear, attentive)" in compare([make_result(0, 0.9), make_result(1, 0.2)])


def test_compare_does_not_call_a_run_learned_before_all_seeds() -> None:
    results = [make_result(seed, 0.3, planned_seeds=(0, 1, 2)) for seed in range(3)]
    assert compare(results[:2]).endswith("| not all seeds yet |")
    assert compare(results).endswith("| yes |")
    assert compare([make_result(0, 0.1)]).endswith("| no (k-NN, linear, attentive) |")
    older = [make_result(seed, 0.3, planned_seeds=None) for seed in range(2)]
    assert compare(older).endswith("| seeds unknown |")


def test_compare_knows_seeds_that_a_protocol_got_later() -> None:
    smoke = PROTOCOLS["smoke"]
    conditions = {"protocol": "smoke", "protocol_digest": smoke.digest, "planned_seeds": (0,)}
    results = [make_result(seed, 0.3, **conditions) for seed in smoke.seeds]
    assert compare(results[:1]).endswith("| not all seeds yet |")
    assert compare(results).endswith("| yes |")
    more_planned = [replace(result, planned_seeds=(0, 1, 2)) for result in results]
    assert compare(more_planned).endswith("| not all seeds yet |")


def test_compare_uses_recorded_seed_plans_for_a_different_protocol_revision() -> None:
    conditions = {"protocol": "imagenet100", "protocol_digest": "older"}
    first = make_result(0, 0.3, planned_seeds=(0,), **conditions)
    second = make_result(1, 0.4, planned_seeds=(0, 1), **conditions)

    assert compare([first, second]).endswith("| yes |")
    assert compare([first, replace(second, planned_seeds=(0, 1, 2))]).endswith(
        "| not all seeds yet |"
    )
    assert compare([first, replace(second, planned_seeds=None)]).endswith("| seeds unknown |")


def test_compare_does_not_rank_variants() -> None:
    low = make_result(0, 0.3, planned_seeds=(0,))
    high = replace(low, variant="lejepa", run_name="b", trained=make_result(0, 0.9).trained)
    table = compare([high, low])
    assert table.index("| a (trained) |") < table.index("| b (trained) |")
    assert "They do not rank the methods." in table
    assert "rank the methods" not in compare([low])


@pytest.mark.parametrize(
    "changes", [{"settings_digest": "other"}, {"settings_digest": None}, {"epochs": 4}]
)
def test_compare_refuses_a_run_put_together_from_different_ones(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="mixes results of different"):
        compare([make_result(0, 0.3), make_result(1, 0.3, **changes)])


@pytest.mark.parametrize("changes", [{"protocol_digest": "q"}, {"dataset_fingerprint": "e"}])
def test_compare_refuses_different_conditions(changes: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="cannot be compared"):
        compare([make_result(0, 0.3), make_result(1, 0.3, **changes)])


@pytest.mark.parametrize("protocol", list(PROTOCOLS))
@pytest.mark.parametrize("variant", ["ijepa", "lejepa"])
def test_command_line_defaults_fit_every_protocol(protocol: str, variant: str) -> None:
    command = ["benchmark", protocol, variant, "--experiment_name", "a", "--path_to_data", "b"]
    args = build_parser().parse_args([*command, "--working_directory", "c"])
    config = jepalib.get_recipe(variant).config_from_args(args)
    PROTOCOLS[protocol].check_model(config)


@pytest.mark.parametrize(("variant", "microbatch_size"), [("ijepa", 128), ("lejepa", 512)])
def test_imagenet100_default_microbatch_sizes(variant: str, microbatch_size: int) -> None:
    args = build_parser().parse_args(
        [
            "benchmark",
            "imagenet100",
            variant,
            "--experiment_name",
            "a",
            "--path_to_data",
            "b",
            "--working_directory",
            "c",
        ]
    )
    assert args.per_gpu_batch_size == 512
    assert args.per_gpu_batch_size // args.gradient_accumulation_steps == microbatch_size


def test_compare_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "a" / "seed_0"
    folder.mkdir(parents=True)
    (folder / "result.json").write_text(json.dumps(asdict(make_result(0, 0.3))))
    main(["compare", str(tmp_path)])
    assert "a (trained)" in capsys.readouterr().out


def test_benchmark_seed_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    received: list[tuple[int, ...]] = []

    def record(
        recipe: Any, model: Any, training: Any, protocol: Protocol, seeds: list[int]
    ) -> list[SeedResult]:
        assert protocol == PROTOCOLS["imagenet100"]
        received.append(tuple(seeds))
        results = [make_result(seed, 0.3) for seed in seeds]
        for result in results:
            folder = training.run_dir / f"seed_{result.seed}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "result.json").write_text(json.dumps(asdict(result)))
        return results

    monkeypatch.setattr("jepalib.cli.run_benchmark", record)
    command = ["benchmark", "imagenet100", "ijepa", "--experiment_name", "run"]
    command += ["--path_to_data", str(tmp_path), "--working_directory", str(tmp_path)]
    (tmp_path / "run" / "seed_0" / "checkpoint_20").mkdir(parents=True)
    main([*command, "--seeds", "1"])
    assert "| a (trained) | ijepa | 1 |" in capsys.readouterr().out
    nested = tmp_path / "run" / "other" / "seed_0"
    nested.mkdir(parents=True)
    other = make_result(0, 0.3, protocol_digest="other")
    (nested / "result.json").write_text(json.dumps(asdict(other)))
    main([*command, "--seeds", "2", "0"])
    assert "| a (trained) | ijepa | 3 |" in capsys.readouterr().out
    main(command)

    with pytest.raises(SystemExit):
        main([*command, "--seeds", "7"])
    with pytest.raises(SystemExit) as error:
        main([*command, "--seeds", "0", "0"])
    assert error.value.code == 2
    assert "--seeds must be unique" in capsys.readouterr().err
    assert received == [(1,), (2, 0), (0, 1, 2)]
