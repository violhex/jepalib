import pytest
import torch

import jepalib
from jepalib.variants.ijepa import (
    IJEPA,
    IJEPABatch,
    IJEPAConfig,
    IJEPAMaskSampler,
    MaskConfig,
)


def make_batch(config: IJEPAConfig) -> IJEPABatch:
    masks = IJEPAMaskSampler(config.grid_size, config.mask).sample(batch_size=2)
    images = torch.randn(2, 3, config.image_size, config.image_size)
    return IJEPABatch(images, masks.context_ids, masks.target_ids)


def test_context_never_overlaps_targets() -> None:
    torch.manual_seed(0)
    for _ in range(50):
        context_ids, target_ids = IJEPAMaskSampler(grid_size=14).sample(batch_size=4)
        assert target_ids.shape[:2] == (4, 4)
        for context, targets in zip(context_ids, target_ids, strict=True):
            assert not set(context.tolist()) & set(targets.flatten().tolist())
            assert int(context.min()) >= 0 and int(context.max()) < 14**2


def test_impossible_blocks_raise_instead_of_looping() -> None:
    with pytest.raises(ValueError, match="min_keep"):
        IJEPAMaskSampler(grid_size=2).sample(batch_size=1)


def test_gradients_reach_only_trainable_parameters(tiny_config: IJEPAConfig) -> None:
    model = IJEPA(tiny_config)
    model(make_batch(tiny_config)).backward()

    assert all(p.grad is not None for p in model.trainable_parameters() if p.requires_grad)
    assert all(p.grad is None for p in model.target_encoder.parameters())


def test_targets_are_normalized_and_blocks_predicted_alone(tiny_config: IJEPAConfig) -> None:
    model = IJEPA(tiny_config).eval()
    images, context_ids, target_ids = batch = make_batch(tiny_config)

    context = model.context_encoder(images, context_ids)
    targets = model.target_encoder(images)
    targets = targets - targets.mean(-1, keepdim=True)
    targets = targets / (targets.var(-1, correction=0, keepdim=True) + 1e-5).sqrt()
    losses = []
    for block in range(target_ids.shape[1]):
        ids = target_ids[:, block]
        predictions = model.predictor(context, context_ids, ids)
        expected = targets.gather(1, ids[..., None].expand(-1, -1, targets.shape[-1]))
        losses.append(model.distance(predictions, expected))
    torch.testing.assert_close(model(batch), torch.stack(losses).mean())


def test_predictions_do_not_depend_on_the_other_blocks(tiny_config: IJEPAConfig) -> None:
    model = IJEPA(tiny_config).eval()
    predictions: list[torch.Tensor] = []
    model.distance = lambda predicted, target: predictions.append(predicted) or predicted.sum()
    images, context_ids, target_ids = make_batch(tiny_config)
    model(IJEPABatch(images, context_ids, target_ids))
    changed = target_ids.clone()
    changed[:, 1:] = target_ids[:, 1:].flip(0)
    model(IJEPABatch(images, context_ids, changed))
    size = target_ids.shape[2]
    first, second = (p.reshape(2, 4, size, -1) for p in predictions)
    torch.testing.assert_close(first[:, 0], second[:, 0])


def test_target_encoder_moves_toward_context_encoder(tiny_config: IJEPAConfig) -> None:
    model = IJEPA(tiny_config)
    with torch.no_grad():
        model.context_encoder.norm.weight.fill_(2.0)
    before = model.target_encoder.norm.weight.clone()

    metrics = model.on_step_end(step=0, total_steps=10)

    expected = before * 0.996 + 2.0 * (1 - 0.996)
    assert metrics == {"ema_momentum": 0.996}
    torch.testing.assert_close(model.target_encoder.norm.weight, expected, check_stride=False)


def test_target_encoder_stays_in_eval_mode(tiny_config: IJEPAConfig) -> None:
    model = IJEPA(tiny_config).train()
    assert model.context_encoder.training
    assert not model.target_encoder.training


def test_checkpoint_keys_are_stable(tiny_config: IJEPAConfig) -> None:
    keys = set(IJEPA(tiny_config).state_dict())
    block = {
        f"{layer}.{kind}"
        for layer in ("norm1", "attn.qkv", "attn.proj", "norm2", "mlp.fc1", "mlp.fc2")
        for kind in ("weight", "bias")
    }
    stack = {"pos_embed", "norm.weight", "norm.bias"} | {f"blocks.0.{key}" for key in block}
    encoder = stack | {"patch_embed.proj.weight", "patch_embed.proj.bias"}
    predictor = stack | {
        "mask_token",
        "input_proj.weight",
        "input_proj.bias",
        "output_proj.weight",
        "output_proj.bias",
    }
    assert keys == {
        *(f"context_encoder.{key}" for key in encoder),
        *(f"target_encoder.{key}" for key in encoder),
        *(f"predictor.{key}" for key in predictor),
    }


def test_encode_returns_one_token_per_patch(tiny_config: IJEPAConfig) -> None:
    assert IJEPA(tiny_config).encode(torch.randn(2, 3, 32, 32)).shape == (2, 64, 16)


def test_create_passes_config_fields() -> None:
    model = jepalib.create("ijepa", image_size=64, mask=MaskConfig(num_targets=2))
    assert isinstance(model, IJEPA)
    assert model.config.grid_size == 4
    assert model.config.mask.num_targets == 2


def test_invalid_config_raises() -> None:
    with pytest.raises(ValueError, match="divisible"):
        IJEPAConfig(image_size=100)


def test_starting_weights_have_the_same_spread_in_every_layer() -> None:
    model = IJEPA()
    matrices = {
        name: weight.std().item()
        for name, weight in model.named_parameters()
        if weight.requires_grad and weight.ndim > 1 and weight.numel() > 10_000
    }
    assert len(matrices) > 70
    for name, spread in matrices.items():
        assert spread == pytest.approx(0.02, rel=0.03), name
