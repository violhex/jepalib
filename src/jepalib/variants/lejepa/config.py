"""Configuration of LeJEPA."""

from dataclasses import dataclass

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
    """

    num_large: int = 2
    num_small: int = 8
    small_size: int = 96
    large_scale: tuple[float, float] = (0.3, 1.0)
    small_scale: tuple[float, float] = (0.05, 0.3)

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
        if not 0.0 <= self.sigreg_weight <= 1.0:
            raise ValueError(f"sigreg_weight must be between 0 and 1, got {self.sigreg_weight}")

    @property
    def grid_size(self) -> int:
        """Number of patches along each side of a large crop."""
        return self.image_size // self.patch_size
