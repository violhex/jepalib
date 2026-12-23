"""Configuration of I-JEPA."""

from dataclasses import dataclass

from jepalib.nn import EMATarget, TransformerConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class MaskConfig:
    """Shape of the context and target blocks.

    Attributes:
        context_scale: Range of the image fraction covered by the context block.
        target_scale: Range of the image fraction covered by a target block.
        aspect_ratio: Range of target block aspect ratios (height / width).
        num_targets: Number of target blocks per image.
        min_keep: Patch count that a valid block must exceed.
        allow_overlap: Whether the context block may overlap target blocks.
    """

    context_scale: tuple[float, float] = (0.85, 1.0)
    target_scale: tuple[float, float] = (0.15, 0.2)
    aspect_ratio: tuple[float, float] = (0.75, 1.5)
    num_targets: int = 4
    min_keep: int = 10
    allow_overlap: bool = False

    def __post_init__(self) -> None:
        """Validate the ranges."""
        for name in ("context_scale", "target_scale"):
            low, high = getattr(self, name)
            if not 0.0 < low <= high <= 1.0:
                raise ValueError(f"{name} must satisfy 0 < low <= high <= 1, got {(low, high)}")
        if not 0.0 < self.aspect_ratio[0] <= self.aspect_ratio[1]:
            raise ValueError(f"aspect_ratio must be positive and sorted, got {self.aspect_ratio}")
        if self.num_targets < 1:
            raise ValueError(f"num_targets must be positive, got {self.num_targets}")


@dataclass(frozen=True, slots=True, kw_only=True)
class IJEPAConfig:
    """Architecture and masking of I-JEPA. The defaults are ViT-B/16 at 224x224.

    Attributes:
        image_size: Height and width of the square input image in pixels.
        patch_size: Height and width of each square patch in pixels.
        in_channels: Number of input image channels.
        encoder: Size of the context and target encoders.
        predictor: Size of the predictor.
        target: Moving average that produces the target encoder.
        mask: Shape of the context and target blocks.
    """

    image_size: int = 224
    patch_size: int = 16
    in_channels: int = 3
    encoder: TransformerConfig = TransformerConfig()
    predictor: TransformerConfig = TransformerConfig(embed_dim=384, depth=6)
    target: EMATarget = EMATarget()
    mask: MaskConfig = MaskConfig()

    def __post_init__(self) -> None:
        """Validate the patch grid."""
        if self.patch_size < 1 or self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({self.image_size}) must be divisible by patch_size "
                f"({self.patch_size})"
            )

    @property
    def grid_size(self) -> int:
        """Number of patches along each side of the image."""
        return self.image_size // self.patch_size
