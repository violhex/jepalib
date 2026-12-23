import logging
from pathlib import Path

import pytest
import torch

import jepalib
from jepalib.cli import main
from jepalib.evaluation import (
    FeatureConfig,
    KNNConfig,
    LinearProbeConfig,
    collapse_metrics,
    effective_rank,
    evaluate_linear,
    score_linear,
)
from jepalib.evaluation.linear import fit_probe
from jepalib.nn import TransformerConfig, normalize_targets
from jepalib.training.checkpoints import save_model
from jepalib.variants.ijepa import IJEPA, IJEPABatch, IJEPAConfig


@pytest.mark.parametrize("batch_size", [40, 4000])
def test_effective_rank_counts_the_used_directions(batch_size: int) -> None:
    generator = torch.Generator().manual_seed(0)
    features = torch.zeros(batch_size, 64)
    features[:, :3] = torch.linalg.qr(
        torch.randn(batch_size, 4, generator=generator).index_fill(1, torch.tensor([0]), 1.0)
    ).Q[:, 1:]

    assert effective_rank(features).item() == pytest.approx(3.0, abs=1e-3)
    assert effective_rank(100 * features + 5).item() == pytest.approx(3.0, abs=1e-2)


def test_effective_rank_follows_the_entropy_of_the_variances() -> None:
    features = torch.tensor([[3.0, 0.0], [-3.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    shares = torch.tensor([0.9, 0.1])
    expected = torch.exp(-(shares * shares.log()).sum())
    torch.testing.assert_close(effective_rank(features), expected)


def test_collapse_to_a_point_and_to_a_line() -> None:
    point = collapse_metrics(torch.ones(8, 4, 16))
    assert point["embedding_std"] == 0
    assert point["effective_rank"] == 1

    line = collapse_metrics(torch.arange(8.0)[:, None, None].expand(8, 4, 16))
    assert line["embedding_std"] > 1
    assert line["effective_rank"].item() == pytest.approx(1.0, abs=1e-3)


def test_collapse_metrics_survive_a_diverged_model() -> None:
    assert collapse_metrics(torch.full((4, 2, 8), torch.nan))["effective_rank"].isnan()
    assert effective_rank(torch.randn(1, 8)) == 1


def test_autocast_does_not_lower_the_precision() -> None:
    features = torch.randn(16, 8, generator=torch.Generator().manual_seed(0))
    with torch.autocast("cpu", torch.bfloat16):
        inside = effective_rank(features)
    assert inside == effective_rank(features)


def test_ijepa_logs_collapse_metrics_without_changing_the_loss(tiny_config: IJEPAConfig) -> None:
    torch.manual_seed(0)
    model = IJEPA(tiny_config)
    ids = torch.arange(64).expand(4, -1)
    batch = IJEPABatch(torch.randn(4, 3, 32, 32), ids[:, :20], ids[:, None, 30:50])
    state = torch.get_rng_state()

    loss = model(batch)

    assert torch.equal(torch.get_rng_state(), state)
    context = model.context_encoder(batch[0], batch[1])
    predictions = model.predictor(context, batch[1], batch[2][:, 0])
    targets = normalize_targets(model.target_encoder(batch[0]))
    assert loss == model.distance(predictions, targets[:, 30:50])
    metrics = model.on_step_end(step=0, total_steps=10)
    assert set(metrics) == {"ema_momentum", "embedding_std", "effective_rank"}
    assert metrics["embedding_std"] > 0


def test_features_can_join_the_last_layers() -> None:
    torch.manual_seed(0)
    encoder = TransformerConfig(embed_dim=16, depth=3, num_heads=2)
    model = IJEPA(IJEPAConfig(image_size=32, patch_size=8, encoder=encoder)).eval()
    images = torch.randn(2, 3, 32, 32)
    before_last: list[torch.Tensor] = []
    model.target_encoder.blocks[1].register_forward_hook(
        lambda module, args, output: before_last.append(output)
    )
    features = model.encode(images, num_layers=2)
    assert features.shape == (2, 16, 32)
    assert torch.equal(features[..., 16:], model.encode(images))
    assert torch.equal(features[..., :16], model.target_encoder.norm(before_last[0]))
    with pytest.raises(ValueError, match="between 1 and 3"):
        model.encode(images, num_layers=4)


def make_clusters(per_class: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    centers = 1000 * torch.eye(3, 6)
    labels = torch.arange(3).repeat(per_class)
    return centers[labels] + torch.randn(len(labels), 6, generator=generator), labels


def test_linear_probe_separates_clusters() -> None:
    train, train_labels = make_clusters(10, seed=0)
    val, val_labels = make_clusters(5, seed=1)
    assert score_linear(train, train_labels, val, val_labels).top1 == 1.0
    assert score_linear(train, train_labels, val, (val_labels + 1) % 3).top1 == 0.0


def test_linear_probe_reaches_the_minimum() -> None:
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(200, 5, generator=generator, dtype=torch.float64)
    labels = torch.randint(3, (200,), generator=generator)
    probe = fit_probe(features.float(), labels, num_classes=3, penalty=0.1)

    inputs = (features - features.mean(0)) / features.std(0, correction=0)
    logits = inputs @ probe.weight.double() + probe.bias.double()
    residual = logits.softmax(1) - torch.nn.functional.one_hot(labels, 3)
    gradient = inputs.T @ residual / len(labels) + 0.1 * probe.weight.double()
    assert gradient.abs().max() < 1e-4
    assert residual.mean(0).abs().max() < 1e-4


def test_validation_labels_do_not_choose_the_penalty() -> None:
    train, train_labels = make_clusters(10, seed=0)
    val, val_labels = make_clusters(5, seed=1)
    first = score_linear(train, train_labels, val, val_labels)
    second = score_linear(train, train_labels, val, val_labels.flip(0))
    assert first.penalty == second.penalty


def test_choosing_a_penalty_needs_enough_samples(
    tiny_config: IJEPAConfig, image_folder: Path
) -> None:
    recipe = jepalib.get_recipe("ijepa")
    model = recipe.build_model(tiny_config)
    with pytest.raises(ValueError, match="at least 5"):
        evaluate_linear(model, recipe, tiny_config, image_folder)

    result = evaluate_linear(
        model, recipe, tiny_config, image_folder, LinearProbeConfig(penalty=0.01), FeatureConfig()
    )
    assert result.penalty == 0.01


def test_evaluate_command_reports_every_measure(
    tiny_config: IJEPAConfig,
    image_folder: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint = save_model(IJEPA(tiny_config), "ijepa", tiny_config, tmp_path / "run", "official")
    command = ["evaluate", str(checkpoint), "--path_to_data", str(image_folder)]
    main([*command, "--num_workers", "0", "--k", "1", "--penalty", "0.01"])
    logging.getLogger("jepalib").handlers.clear()

    output = capsys.readouterr().err
    for name in ("k-NN top1=", "embedding_std=", "effective_rank=", "linear top1="):
        assert name in output


@pytest.mark.parametrize(
    "build",
    [
        lambda: LinearProbeConfig(penalty=-1.0),
        lambda: LinearProbeConfig(max_iterations=0),
        lambda: KNNConfig(k=0),
        lambda: FeatureConfig(train_images_per_class=0),
    ],
)
def test_invalid_config_raises(build: object) -> None:
    assert callable(build)
    with pytest.raises(ValueError, match="must"):
        build()
