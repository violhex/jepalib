from pathlib import Path

import pytest
import torch

from jepalib.cli import main
from jepalib.nn import TransformerConfig
from jepalib.training import load_model
from jepalib.variants.ijepa import IJEPA, IJEPABatch, IJEPAConfig, load_official_checkpoint

OFFICIAL_PREDICTOR_NAMES = {
    "input_proj": "predictor_embed",
    "pos_embed": "predictor_pos_embed",
    "blocks": "predictor_blocks",
    "norm": "predictor_norm",
    "output_proj": "predictor_proj",
    "mask_token": "mask_token",
}


@pytest.fixture
def model() -> IJEPA:
    config = IJEPAConfig(
        image_size=32,
        patch_size=8,
        encoder=TransformerConfig(embed_dim=192, depth=2, num_heads=3, mlp_ratio=48 / 11),
        predictor=TransformerConfig(embed_dim=48, depth=1, num_heads=3),
    )
    model = IJEPA(config)
    with torch.no_grad():
        for parameter in model.target_encoder.parameters():
            parameter.add_(0.01)
    return model.eval()


@pytest.fixture
def official_file(model: IJEPA, tmp_path: Path) -> Path:
    predictor = {}
    for name, value in model.predictor.state_dict().items():
        head, separator, tail = name.partition(".")
        predictor[f"module.{OFFICIAL_PREDICTOR_NAMES[head]}{separator}{tail}"] = value
    checkpoint = {
        "encoder": {f"module.{k}": v for k, v in model.context_encoder.state_dict().items()},
        "target_encoder": {f"module.{k}": v for k, v in model.target_encoder.state_dict().items()},
        "predictor": predictor,
        "opt": {"state": {}, "param_groups": [{"lr": 0.1}]},
        "scaler": None,
        "epoch": 300,
    }
    path = tmp_path / "official.pth.tar"
    torch.save(checkpoint, path)
    return path


def test_official_weights_give_the_same_loss_and_features(
    model: IJEPA, official_file: Path
) -> None:
    loaded = load_official_checkpoint(official_file)
    images = torch.randn(2, 3, 32, 32)
    ids = torch.arange(16).expand(2, -1)
    batch = IJEPABatch(images, ids[:, :6], ids[:, 8:].unflatten(1, (2, 4)))

    assert torch.equal(loaded.encode(images), model.encode(images))
    assert loaded(batch) == model(batch)
    assert loaded.config.encoder.num_heads == loaded.config.predictor.num_heads == 3
    assert not any(p.requires_grad for p in loaded.target_encoder.parameters())
    assert not loaded.context_encoder.pos_embed.requires_grad
    assert loaded.context_encoder.norm.weight.requires_grad


def test_convert_command_writes_a_loadable_checkpoint(
    model: IJEPA, official_file: Path, tmp_path: Path
) -> None:
    output = tmp_path / "converted"
    command = ["convert", "ijepa", str(official_file), "--output", str(output)]
    main(command)
    images = torch.randn(1, 3, 32, 32)
    assert torch.equal(load_model(output / "official").encode(images), model.encode(images))
    with pytest.raises(FileExistsError):
        main(command)


def test_other_files_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "other.pth"
    torch.save({"encoder": {}}, path)
    with pytest.raises(ValueError, match="not an official"):
        load_official_checkpoint(path)
