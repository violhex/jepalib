"""Configuration of LeJEPA."""

from dataclasses import dataclass, field

from jepalib.base import ADDED_LATER
from jepalib.nn import SIGReg, TransformerConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewConfig:
    """Random crops taken from every image.

    Attributes:
        num_large: Number of large crops, whose mean embedding is the prediction target.
        num_small: Number of small crops.
        small_size: Height and width of the small crops in pixels.
        large_scale: Range of the image fraction covered by a large crop.
        small_scale: Range of the image fraction covered by a small crop.
        color_jitter: Largest change of brightness, contrast, saturation, and hue.
        blur_kernel_size: Width of the blur kernel in pixels, or None for one that fits the radius.
        solarize_probability: Share of the crops that are solarized.
    """

    num_large: int = 2
    num_small: int = 8
    small_size: int = 96
    large_scale: tuple[float, float] = (0.3, 1.0)
    small_scale: tuple[float, float] = (0.05, 0.3)
    color_jitter: tuple[float, float, float, float] = field(
        default=(0.4, 0.4, 0.2, 0.1), metadata=ADDED_LATER
    )
    blur_kernel_size: int | None = field(default=None, metadata=ADDED_LATER)
    solarize_probability: float = field(default=0.2, metadata=ADDED_LATER)

    def __post_init__(self) -> None:
        """Validate the counts and ranges."""
        if self.num_large < 1 or self.num_small < 0 or self.num_large + self.num_small < 2:
            raise ValueError(
                f"views need a large crop and at least two crops in total, got {self.num_large} "
                f"large and {self.num_small} small"
            )
        for name in ("large_scale", "small_scale"):
            low, high = getattr(self, name)
            if not 0.0 < low <= high <= 1.0:
                raise ValueError(f"{name} must satisfy 0 < low <= high <= 1, got {(low, high)}")
        if self.blur_kernel_size is not None and self.blur_kernel_size % 2 != 1:
            raise ValueError(f"blur_kernel_size must be odd, got {self.blur_kernel_size}")
        if not 0.0 <= self.solarize_probability <= 1.0:
            raise ValueError(
                f"solarize_probability must be between 0 and 1, got {self.solarize_probability}"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class ProjectorConfig:
    """Size of the MLP between the encoder and the loss.

    Attributes:
        hidden_dim: Dimension of the hidden layers.
        output_dim: Dimension of the embeddings that the loss acts on.
        num_layers: Number of linear layers.
    """

    hidden_dim: int = 2048
    output_dim: int = 64
    num_layers: int = 3

    def __post_init__(self) -> None:
        """Validate the dimensions."""
        if min(self.hidden_dim, self.output_dim, self.num_layers) < 1:
            raise ValueError("hidden_dim, output_dim, and num_layers must be positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class LeJEPAConfig:
    """Architecture, views, and loss of LeJEPA. The defaults are ViT-B/16 at 224x224.

    Attributes:
        image_size: Height and width of the large crops in pixels.
        patch_size: Height and width of each square patch in pixels.
        in_channels: Number of input image channels.
        encoder: Size of the encoder.
        class_token_dim: Dimension of the image features that a linear layer reads from a class
            token, or None to average the patches. With a class token the encoder also has learned
            positions and the initial weights of timm, like the authors' minimal example.
        projector: Size of the projector.
        views: Random crops taken from every image.
        sigreg: Regularizer that prevents collapse.
        sigreg_weight: Share of the regularizer in the loss, lambda in the paper. The prediction
            term gets the rest.
    """

    image_size: int = 224
    patch_size: int = 16
    in_channels: int = 3
    encoder: TransformerConfig = TransformerConfig(drop_path=0.1)
    class_token_dim: int | None = field(default=None, metadata=ADDED_LATER)
    projector: ProjectorConfig = ProjectorConfig()
    views: ViewConfig = ViewConfig()
    sigreg: SIGReg = SIGReg()
    sigreg_weight: float = 0.05

    def __post_init__(self) -> None:
        """Validate the patch grids and the loss weight."""
        for name, size in (
            ("image_size", self.image_size),
            ("small_size", self.views.small_size),
        ):
            if self.patch_size < 1 or size < 1 or size % self.patch_size != 0:
                raise ValueError(
                    f"{name} ({size}) must be divisible by patch_size ({self.patch_size})"
                )
        if self.class_token_dim is not None and self.class_token_dim < 1:
            raise ValueError(f"class_token_dim must be positive, got {self.class_token_dim}")
        if not 0.0 <= self.sigreg_weight <= 1.0:
            raise ValueError(f"sigreg_weight must be between 0 and 1, got {self.sigreg_weight}")

    @property
    def grid_size(self) -> int:
        """Number of patches along each side of a large crop."""
        return self.image_size // self.patch_size
