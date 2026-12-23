import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
from torch import Tensor

from jepalib.evaluation import score_retrieval, score_states, score_surprise, swap_endings
from jepalib.nn import normalize_targets
from jepalib.variants.vjepa import VJEPA, VJEPAConfig
from jepalib.variants.vjepa.masking import TubeMasks


@pytest.fixture(scope="module")
def script() -> ModuleType:
    path = Path(__file__).parents[1] / "benchmarks" / "inspect_vjepa.py"
    spec = importlib.util.spec_from_file_location("inspect_vjepa", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["inspect_vjepa"] = module
    spec.loader.exec_module(module)
    return module


def test_state_probe_reads_what_is_there_and_only_that() -> None:
    generator = torch.Generator().manual_seed(0)
    angle = 2 * math.pi * torch.rand(1500, generator=generator)
    heading = torch.stack([angle.sin(), angle.cos()], dim=1)
    absent = torch.randn(1500, 1, generator=generator)
    mixing = torch.randn(2, 32, generator=generator)
    noise = torch.randn(1500, 32, generator=generator)
    features = 5 + heading @ mixing + 0.05 * noise

    states = {"heading": heading, "absent": absent}
    scores = score_states(
        features[:1000],
        {name: values[:1000] for name, values in states.items()},
        features[1000:],
        {name: values[1000:] for name, values in states.items()},
    )
    assert scores["heading"] > 0.99
    assert scores["absent"] < 0.05


def test_state_probe_survives_collapsed_features() -> None:
    states = {"x": torch.arange(20.0)[:, None]}
    scores = score_states(torch.ones(20, 4), states, torch.ones(20, 4), states)
    assert scores["x"] == pytest.approx(0, abs=1e-6)


def test_state_probe_rejects_unusable_input() -> None:
    features, states = torch.randn(4, 2), {"x": torch.randn(4, 1)}
    with pytest.raises(ValueError, match="at least 5"):
        score_states(features, states, features, states)
    with pytest.raises(ValueError, match="same quantities"):
        score_states(features, states, features, {"y": states["x"]})


def test_retrieval_of_perfect_and_collapsed_features() -> None:
    features = torch.randn(300, 16, generator=torch.Generator().manual_seed(0))
    perfect = score_retrieval(features, 3 * features, chunk_size=128)
    assert perfect.top1 == 1
    assert perfect.bits == pytest.approx(perfect.max_bits)
    assert perfect.max_bits == pytest.approx(math.lgamma(301) / 300 / math.log(2))

    collapsed = score_retrieval(torch.ones(300, 16), torch.ones(300, 16))
    assert collapsed.bits == pytest.approx(0, abs=1e-9)
    assert collapsed.top1 == pytest.approx(1 / 300)


def test_retrieval_sees_what_a_class_probe_misses() -> None:
    generator = torch.Generator().manual_seed(0)
    classes = torch.eye(8).repeat_interleave(64, dim=0)
    first, second = (classes + 1e-3 * torch.randn(512, 8, generator=generator) for _ in range(2))
    result = score_retrieval(first, second)
    assert result.bits == pytest.approx(3, abs=0.2)
    assert result.max_bits > 7


def test_retrieval_rejects_unmatched_views() -> None:
    with pytest.raises(ValueError, match="shapes"):
        score_retrieval(torch.ones(3, 2), torch.ones(4, 2))
    with pytest.raises(ValueError, match="at least two"):
        score_retrieval(torch.ones(1, 2), torch.ones(1, 2))


def test_swapped_endings_hold_the_same_frames() -> None:
    first, second = torch.randn(2, 2, 3, 6, 4, 4).unbind(0)
    impossible = swap_endings(first, second, 2)
    torch.testing.assert_close(impossible[0][:, :, :2], first[:, :, :2])
    torch.testing.assert_close(impossible[0][:, :, 2:], second[:, :, 2:])
    torch.testing.assert_close(sum(impossible), first + second)
    for num_frames in (0, 6):
        with pytest.raises(ValueError, match="num_frames"):
            swap_endings(first, second, num_frames)


def test_surprise_score_counts_sets() -> None:
    possible = torch.tensor([[1.0, 1.0], [1.0, 3.0], [2.0, 2.0], [1.0, 1.0]])
    impossible = torch.tensor([[2.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 3.0]])
    result = score_surprise(possible, impossible)
    assert result.accuracy == pytest.approx((1 + 0 + 0.5 + 1) / 4)
    assert result.relative_surprise == pytest.approx(14 / 12 - 1)
    with pytest.raises(ValueError, match="shape"):
        score_surprise(possible[:, :1], impossible[:, :1])


def test_context_never_sees_the_future(tiny_vjepa_config: VJEPAConfig) -> None:
    torch.manual_seed(0)
    model = VJEPA(tiny_vjepa_config).eval()
    seen: list[Tensor] = []
    model.predictor.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0]))
    clips = torch.randn(2, 3, 4, 32, 32)
    other = clips.clone()
    other[:, :, 2:] = torch.randn(2, 3, 2, 32, 32)

    surprise = model.surprise(clips, 1)
    model.surprise(other, 1)
    assert surprise.shape == (2, 1)
    assert torch.equal(seen[0], seen[1])


def test_surprise_is_the_training_error_of_the_future(tiny_vjepa_config: VJEPAConfig) -> None:
    torch.manual_seed(0)
    model = VJEPA(tiny_vjepa_config).eval()
    model.target_encoder.norm.weight.data.uniform_(0.1, 3)
    clips = torch.randn(2, 3, 4, 32, 32)
    ids = torch.arange(128).expand(2, -1)
    masks = TubeMasks(ids[:, :64], ids[:, 64:], torch.ones(2))
    with torch.no_grad():
        loss = model._masked_loss(clips, normalize_targets(model.encode_targets(clips)), masks, 1)
    torch.testing.assert_close(model.surprise(clips, 1).mean(), loss)


def test_surprise_rejects_unusable_clips(tiny_vjepa_config: VJEPAConfig) -> None:
    model = VJEPA(tiny_vjepa_config)
    for steps in (0, 2):
        with pytest.raises(ValueError, match="num_context_steps"):
            model.surprise(torch.randn(1, 3, 4, 32, 32), steps)
    with pytest.raises(ValueError, match="expected clips"):
        model.surprise(torch.randn(1, 3, 2, 32, 32), 1)


def test_rendered_scenes_move_and_swap_smoothly(
    script: ModuleType, tiny_vjepa_config: VJEPAConfig
) -> None:
    scenes = script.sample_scenes(16, torch.Generator().manual_seed(0))
    silence = torch.zeros(16, 4, 32, 32)
    clips = script.render(scenes, tiny_vjepa_config, silence)
    assert clips.shape == (16, 3, 4, 32, 32)
    assert (clips.flatten(2).amax(2) == scenes.brightness[:, None]).all()

    others = script.alternative_scenes(scenes)
    turned = script.render(others["turn"], tiny_vjepa_config, silence)
    torch.testing.assert_close(turned[:, :, 2], clips[:, :, 2])
    assert not torch.equal(turned[:, :, 3], clips[:, :, 3])
    recolored = others["recolor"].brightness
    assert ((recolored - scenes.brightness).abs() - 0.25).abs().max() < 1e-6
    assert recolored.min() >= 0.5 and recolored.max() <= 1
