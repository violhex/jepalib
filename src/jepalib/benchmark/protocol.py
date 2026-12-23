"""What every variant has in common in a benchmark.

A protocol fixes the data, the encoder, the compute budget, the seeds, and the scoring. How the
encoder learns stays with the variant: its views or masks, loss, collapse prevention, and
optimization settings are the method under test.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from jepalib.evaluation import AttentiveProbeConfig, KNNConfig, LinearProbeConfig
from jepalib.nn import TransformerConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class Protocol:
    """Fixed conditions of an image benchmark.

    Attributes:
        name: Name that selects the protocol.
        summary: One-line description of the protocol.
        num_classes: Number of classes that the prepared dataset must have.
        image_size: Height and width of the encoder input in pixels.
        patch_size: Height and width of each square patch in pixels.
        encoder: Size of the encoder. Its regularization stays with the variant.
        training_flops: Floating point operations that one training run may spend on forward and
            backward passes. Epochs would not be a fair unit, because variants that encode many
            crops of an image do far more work per epoch.
        seeds: Seeds of the training runs.
        knn: Samples that every scorer sees, and the voting of the k-NN classifier.
        linear: Fitting of the linear probe.
        attentive: Training of the attentive probe.
    """

    name: str
    summary: str
    num_classes: int
    image_size: int
    patch_size: int
    encoder: TransformerConfig
    training_flops: float
    seeds: tuple[int, ...] = (0, 1, 2)
    knn: KNNConfig = field(default_factory=lambda: KNNConfig(train_images_per_class=500))
    linear: LinearProbeConfig = LinearProbeConfig()
    attentive: AttentiveProbeConfig = AttentiveProbeConfig()

    @property
    def digest(self) -> str:
        """Short hash of the conditions that results must share to be comparable.

        It leaves out the seeds, so that a protocol can get more of them later.
        """
        conditions = asdict(self)
        del conditions["summary"], conditions["seeds"]
        encoded = json.dumps(conditions, sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()[:12]

    @property
    def variant_flags(self) -> dict[str, Any]:
        """Command-line flags of a variant that the protocol decides."""
        return {
            "img_size": self.image_size,
            "patch_size": self.patch_size,
            "encoder_embed_dim": self.encoder.embed_dim,
            "encoder_depth": self.encoder.depth,
            "encoder_num_heads": self.encoder.num_heads,
        }

    def adapted_flags(self, variant: str) -> dict[str, Any]:
        """Scale the default flags of a variant to the size of the protocol.

        The proportions are those of the papers: small crops are 96 pixels wide in a 224 pixel
        image, and the I-JEPA predictor is half as wide as a ViT-B, with 32 dimensions per head.
        I-JEPA cuts all masks of a batch to the shortest one, so the default batch of 512 is split
        into four of 128 images, the batch per GPU in the official configurations.

        Args:
            variant: Name of the variant.

        Returns:
            Flags whose usual defaults only suit ViT-B at 224x224.
        """
        if variant == "ijepa":
            width = self.encoder.embed_dim // 2
            return {
                "predictor_embed_dim": width,
                "predictor_num_heads": width // 32,
                "gradient_accumulation_steps": 4,
            }
        if variant == "lejepa":
            patches = round(96 / 224 * self.image_size / self.patch_size)
            return {"small_crop_size": max(1, patches) * self.patch_size}
        return {}

    def check_model(self, model_config: Any) -> None:
        """Check that a variant uses the shared encoder and input.

        Args:
            model_config: Configuration of the variant.

        Raises:
            ValueError: If the configuration differs from the protocol, or if it is for video.
        """
        if hasattr(model_config, "num_frames"):
            raise ValueError("this benchmark is for images, video variants need their own")
        for expected_config, actual_config, names in (
            (self, model_config, ("image_size", "patch_size")),
            (self.encoder, model_config.encoder, ("embed_dim", "depth", "num_heads", "mlp_ratio")),
        ):
            for name in names:
                expected, actual = getattr(expected_config, name), getattr(actual_config, name)
                if actual != expected:
                    raise ValueError(
                        f"protocol {self.name} fixes {name} to {expected}, got {actual}"
                    )


_IMAGENET100 = Protocol(
    name="imagenet100",
    summary="ViT-S/14 at 140x140 on ImageNet-100, three seeds",
    num_classes=100,
    image_size=140,
    patch_size=14,
    encoder=TransformerConfig(embed_dim=384, depth=12, num_heads=6),
    training_flops=1e17,
)

_SMOKE = Protocol(
    name="smoke",
    summary="Tiny ViT at 140x140 on Imagenette, to test the benchmark itself on a CPU",
    num_classes=10,
    image_size=140,
    patch_size=14,
    encoder=TransformerConfig(embed_dim=192, depth=3, num_heads=3),
    training_flops=2e14,
    seeds=(0, 1),
    knn=KNNConfig(train_images_per_class=500, val_images_per_class=300),
)

PROTOCOLS: Mapping[str, Protocol] = {protocol.name: protocol for protocol in (_IMAGENET100, _SMOKE)}
