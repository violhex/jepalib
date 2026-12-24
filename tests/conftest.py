import os
from pathlib import Path

import pytest
import torch
from PIL import Image

from jepalib.nn import SIGReg, TransformerConfig
from jepalib.variants.ijepa import IJEPAConfig, MaskConfig
from jepalib.variants.lejepa import LeJEPAConfig, ProjectorConfig, ViewConfig
from jepalib.variants.vjepa import VJEPAConfig


@pytest.fixture(autouse=True)
def no_outside_git(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


@pytest.fixture
def tiny_config() -> IJEPAConfig:
    return IJEPAConfig(
        image_size=32,
        patch_size=4,
        encoder=TransformerConfig(embed_dim=16, depth=1, num_heads=2),
        predictor=TransformerConfig(embed_dim=8, depth=1, num_heads=2),
        mask=MaskConfig(min_keep=4),
    )


@pytest.fixture
def tiny_lejepa_config() -> LeJEPAConfig:
    return LeJEPAConfig(
        image_size=32,
        patch_size=4,
        encoder=TransformerConfig(embed_dim=16, depth=1, num_heads=2),
        projector=ProjectorConfig(hidden_dim=32, output_dim=8),
        views=ViewConfig(num_small=3, small_size=16),
        sigreg=SIGReg(num_directions=32),
    )


@pytest.fixture
def tiny_vjepa_config() -> VJEPAConfig:
    return VJEPAConfig(
        image_size=32,
        patch_size=4,
        num_frames=4,
        frame_stride=2,
        encoder=TransformerConfig(embed_dim=16, depth=1, num_heads=2),
        predictor=TransformerConfig(embed_dim=8, depth=1, num_heads=2),
    )


@pytest.fixture
def image_folder(tmp_path: Path) -> Path:
    generator = torch.Generator().manual_seed(0)
    root = tmp_path / "data"
    for split in ("train", "val"):
        for label in range(2):
            folder = root / split / f"class_{label}"
            folder.mkdir(parents=True)
            for index in range(4):
                pixels = torch.randint(0, 100, (40, 40, 3), generator=generator, dtype=torch.uint8)
                pixels[..., label] += 150
                Image.fromarray(pixels.numpy()).save(folder / f"{index}.png")
    return root
