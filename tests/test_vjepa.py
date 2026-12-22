import pickle
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from accelerate.state import AcceleratorState, GradientState
from torch import Tensor

import jepalib
from jepalib.data import ClipReader, clip_eval_transform, clip_train_transform
from jepalib.evaluation import KNNConfig, evaluate_knn
from jepalib.nn import sincos_2d, sincos_3d
from jepalib.training import TrainingConfig, load_model
from jepalib.variants.vjepa import (
    VJEPA,
    MaskConfig,
    TubeMaskSampler,
    VJEPABatch,
    VJEPAConfig,
)

SHORT_RANGE = MaskConfig(num_blocks=8, scale=0.15)
LONG_RANGE = MaskConfig(num_blocks=2, scale=0.7)


def make_batch(config: VJEPAConfig, batch_size: int = 3) -> VJEPABatch:
    size = config.image_size
    clips = [(torch.randn(3, config.num_frames, size, size), 0) for _ in range(batch_size)]
    batch = jepalib.get_recipe("vjepa").build_collate(config)(clips)
    assert isinstance(batch, VJEPABatch)
    return batch


@pytest.mark.parametrize("mask", [SHORT_RANGE, LONG_RANGE])
def test_masks_split_the_frame_and_repeat_in_time(mask: MaskConfig) -> None:
    torch.manual_seed(0)
    for _ in range(20):
        visible, hidden, _ = TubeMaskSampler(14, 8, mask).sample(batch_size=4)
        for ids in (visible, hidden):
            steps = ids.unflatten(1, (8, -1))
            offsets = 14**2 * torch.arange(8)[None, :, None]
            assert torch.equal(steps - offsets, steps[:, :1].expand_as(steps))
            assert int(steps[:, 0].min()) >= 0 and int(steps[:, 0].max()) < 14**2
        for clip_visible, clip_hidden in zip(visible, hidden, strict=True):
            tokens = clip_visible.tolist() + clip_hidden.tolist()
            assert len(set(tokens)) == len(tokens)


@pytest.mark.parametrize(("mask", "expected"), [(SHORT_RANGE, 0.63), (LONG_RANGE, 0.81)])
def test_masks_hide_the_measured_share(mask: MaskConfig, expected: float) -> None:
    torch.manual_seed(0)
    sampler = TubeMaskSampler(14, 1, replace(mask, min_visible=0.0))
    masks = torch.stack([sampler.sample_frame_mask() for _ in range(2000)]).float()
    assert masks.mean().item() == pytest.approx(expected, abs=0.01)

    share = masks.mean(0)
    assert min(share[0].min(), share[-1].min(), share[:, 0].min(), share[:, -1].min()) > 0


def test_masks_leave_enough_visible() -> None:
    torch.manual_seed(0)
    sampler = TubeMaskSampler(14, 1, LONG_RANGE)
    assert all(sampler.sample_frame_mask().float().mean() < 0.9 for _ in range(500))


def test_impossible_masks_raise_instead_of_looping() -> None:
    sampler = TubeMaskSampler(4, 1, MaskConfig(num_blocks=1, scale=0.7, min_visible=0.5))
    with pytest.raises(ValueError, match="visible"):
        sampler.sample(batch_size=1)


def test_positions_encode_time_height_and_width() -> None:
    positions = sincos_3d(16, num_steps=3, grid_size=4).unflatten(1, (3, 4, 4))[0]
    torch.testing.assert_close(positions[2, :, :, 8:].flatten(0, 1), sincos_2d(8, 4)[0])
    assert torch.equal(positions[1, 0, 0, :8], positions[1, 3, 2, :8])
    assert not torch.equal(positions[1, 0, 0, :8], positions[2, 0, 0, :8])
    with pytest.raises(ValueError, match="eight"):
        sincos_3d(12, 2, 2)


def test_encoder_cannot_see_hidden_pixels(tiny_vjepa_config: VJEPAConfig) -> None:
    config = tiny_vjepa_config
    model = VJEPA(config).eval()
    clips, masks, _ = make_batch(config)

    noise = torch.randn_like(clips)
    is_hidden = torch.zeros(len(clips), config.num_steps * config.grid_size**2, dtype=torch.bool)
    is_hidden.scatter_(1, masks.hidden_ids, True)
    pixels = is_hidden.unflatten(1, (config.num_steps, config.grid_size, config.grid_size))
    for dim, size in ((1, config.tubelet_size), (2, config.patch_size), (3, config.patch_size)):
        pixels = pixels.repeat_interleave(size, dim)
    changed = torch.where(pixels[:, None], noise, clips)

    def encode(inputs: Tensor) -> Tensor:
        return model.context_encoder(inputs, masks.visible_ids)

    assert torch.equal(encode(clips), encode(changed))
    assert not torch.allclose(model.encode_targets(clips), model.encode_targets(changed))


def test_loss_is_the_mean_of_both_masks(tiny_vjepa_config: VJEPAConfig) -> None:
    model = VJEPA(tiny_vjepa_config).eval()
    batch = make_batch(tiny_vjepa_config)
    targets = model.encode(batch.clips)

    losses = []
    for visible, hidden, _ in (batch.short_range, batch.long_range):
        predicted = model.predictor(model.context_encoder(batch.clips, visible), visible, hidden)
        errors = [
            (predicted[clip, index] - targets[clip, token]).abs().mean()
            for clip, tokens in enumerate(hidden.tolist())
            for index, token in enumerate(tokens)
        ]
        losses.append(torch.stack(errors).mean())
    torch.testing.assert_close(model(batch), (losses[0] + losses[1]) / 2)


def test_gradients_reach_only_trainable_parameters(tiny_vjepa_config: VJEPAConfig) -> None:
    model = VJEPA(tiny_vjepa_config)
    model(make_batch(tiny_vjepa_config)).backward()
    assert all(p.grad is not None for p in model.trainable_parameters() if p.requires_grad)
    assert all(p.grad is None for p in model.target_encoder.parameters())


def test_target_encoder_follows_the_context_encoder(tiny_vjepa_config: VJEPAConfig) -> None:
    model = VJEPA(tiny_vjepa_config).train()
    assert not model.target_encoder.training
    model(make_batch(tiny_vjepa_config))
    with torch.no_grad():
        model.context_encoder.norm.weight.fill_(2.0)
    before = model.target_encoder.norm.weight.clone()

    metrics = model.on_step_end(step=0, total_steps=10)

    expected = before * 0.998 + 2.0 * (1 - 0.998)
    torch.testing.assert_close(model.target_encoder.norm.weight, expected, check_stride=False)
    assert set(metrics) == {
        "ema_momentum",
        "embedding_std",
        "effective_rank",
        "short_range_hidden",
        "long_range_hidden",
    }
    assert metrics["embedding_std"] > 0


def test_encode_accepts_clips_and_images(tiny_vjepa_config: VJEPAConfig) -> None:
    model = VJEPA(tiny_vjepa_config).eval()
    images = torch.randn(2, 3, 32, 32)
    assert model.encode(torch.randn(2, 3, 4, 32, 32)).shape == (2, 128, 16)
    assert model.encode(torch.randn(2, 3, 4, 48, 48)).shape == (2, 288, 16)
    assert torch.equal(model.encode(images), model.encode(images[:, :, None].repeat(1, 1, 2, 1, 1)))
    with pytest.raises(ValueError, match="at most 4 frames"):
        model.encode(torch.randn(2, 3, 6, 32, 32))


def test_augmentation_is_the_same_in_every_frame() -> None:
    torch.manual_seed(0)
    still = torch.randint(256, (3, 40, 50), dtype=torch.uint8).expand(4, -1, -1, -1)
    for transform in (clip_train_transform(32), clip_eval_transform(32)):
        clip = transform(still)
        assert clip.shape == (3, 4, 32, 32)
        assert torch.equal(clip, clip[:, :1].expand_as(clip))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"image_size": 100}, "image_size"),
        ({"num_frames": 5}, "num_frames"),
        ({"frame_stride": 0}, "frame_stride"),
    ],
)
def test_invalid_config_raises(changes: dict[str, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        jepalib.create("vjepa", **changes)


@pytest.fixture
def video_root(tmp_path: Path) -> Path:
    pytest.importorskip("torchcodec")
    root = tmp_path / "videos"
    for split in ("train", "val"):
        for label, color in enumerate(("red", "blue")):
            folder = root / split / color
            folder.mkdir(parents=True)
            for index in range(4):
                source = f"color={color}:size=64x48:rate=10:duration={0.3 + 0.4 * index + label}"
                command = ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", source]
                subprocess.run([*command, str(folder / f"{index}.mp4")], check=True)
    return root


def test_reader_places_clips() -> None:
    pytest.importorskip("torchcodec")
    reader = ClipReader(num_frames=4, frame_stride=3, random_start=False)
    assert reader.frame_indices(20) == [5, 8, 11, 14]
    assert reader.frame_indices(5) == [0, 3, 4, 4]
    assert reader.frame_indices(1) == [0, 0, 0, 0]

    shuffled = ClipReader(num_frames=4, frame_stride=3, random_start=True)
    starts = {shuffled.frame_indices(12)[0] for _ in range(100)}
    assert starts == {0, 1, 2}


def test_video_training_can_resume_and_be_evaluated(
    tiny_vjepa_config: VJEPAConfig, video_root: Path, tmp_path: Path
) -> None:
    recipe = jepalib.get_recipe("vjepa")
    pickle.loads(pickle.dumps(recipe.build_dataset(tiny_vjepa_config, video_root)))

    def run(resume: str | None = None) -> VJEPA:
        AcceleratorState._reset_state(True)
        GradientState._reset_state()
        config = TrainingConfig(
            experiment_name="run",
            path_to_data=video_root,
            working_directory=tmp_path,
            epochs=3,
            warmup_epochs=0,
            per_gpu_batch_size=4,
            save_checkpoint_interval=1,
            resume_from_checkpoint=resume,
            num_workers=0,
            seed=0,
        )
        model = jepalib.train(recipe, tiny_vjepa_config, config)
        assert isinstance(model, VJEPA)
        return model.cpu()

    trained = run()
    resumed = run(resume="checkpoint_1")
    for name, value in trained.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[name], value, msg=name)

    loaded = load_model(tmp_path / "run" / "checkpoint_2")
    assert loaded.config == tiny_vjepa_config
    knn = KNNConfig(k=1, eval_batch_size=4)
    assert evaluate_knn(loaded, recipe, tiny_vjepa_config, video_root, knn).top1 == 1.0
