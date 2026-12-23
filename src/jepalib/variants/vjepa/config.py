"""Configuration of V-JEPA."""

from dataclasses import dataclass

from jepalib.nn import EMATarget, TransformerConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class MaskConfig:
    """Shape of one mask, a union of rectangles hidden in every frame.

    Attributes:
        num_blocks: Number of rectangles, which may overlap.
        scale: Fraction of the frame covered by each rectangle.
        aspect_ratio: Range of rectangle aspect ratios (height / width).
        min_visible: Visible fraction of the frame that a mask must exceed. Masks that do not are
            drawn again. By default a mask only has to leave something visible.
    """

    num_blocks: int
    scale: float
    aspect_ratio: tuple[float, float] = (0.75, 1.5)
    min_visible: float = 0.0

    def __post_init__(self) -> None:
        """Validate the counts and ranges."""
        if self.num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {self.num_blocks}")
        if not 0.0 < self.scale < 1.0:
            raise ValueError(f"scale must be between 0 and 1, got {self.scale}")
        if not 0.0 < self.aspect_ratio[0] <= self.aspect_ratio[1]:
            raise ValueError(f"aspect_ratio must be positive and sorted, got {self.aspect_ratio}")
        if not 0.0 <= self.min_visible < 1.0:
            raise ValueError(f"min_visible must be at least 0 and below 1, got {self.min_visible}")


@dataclass(frozen=True, slots=True, kw_only=True)
class VJEPAConfig:
    """Architecture, clips, and masking of V-JEPA. The defaults are ViT-B/16 at 16x224x224.

    Attributes:
        image_size: Height and width of the square frames in pixels.
        patch_size: Height and width of each tubelet in pixels.
        num_frames: Number of frames in a clip.
        frame_stride: Distance between two frames of a clip, in frames of the video.
        tubelet_size: Number of frames in each tubelet.
        in_channels: Number of input video channels.
        encoder: Size of the context and target encoders.
        predictor: Size of the predictor.
        target: Moving average that produces the target encoder.
        short_range: Mask of many small rectangles.
        long_range: Mask of a few large rectangles.
    """

    image_size: int = 224
    patch_size: int = 16
    num_frames: int = 16
    frame_stride: int = 4
    tubelet_size: int = 2
    in_channels: int = 3
    encoder: TransformerConfig = TransformerConfig()
    predictor: TransformerConfig = TransformerConfig(embed_dim=384)
    target: EMATarget = EMATarget(start=0.998)
    short_range: MaskConfig = MaskConfig(num_blocks=8, scale=0.15)
    long_range: MaskConfig = MaskConfig(num_blocks=2, scale=0.7)

    def __post_init__(self) -> None:
        """Validate the token grid."""
        if self.frame_stride < 1:
            raise ValueError(f"frame_stride must be positive, got {self.frame_stride}")
        for name, size, divisor_name, divisor in (
            ("image_size", self.image_size, "patch_size", self.patch_size),
            ("num_frames", self.num_frames, "tubelet_size", self.tubelet_size),
        ):
            if divisor < 1 or size < 1 or size % divisor != 0:
                raise ValueError(f"{name} ({size}) must be divisible by {divisor_name} ({divisor})")

    @property
    def grid_size(self) -> int:
        """Number of patches along each side of a frame."""
        return self.image_size // self.patch_size

    @property
    def num_steps(self) -> int:
        """Number of time steps in the tokens of a clip."""
        return self.num_frames // self.tubelet_size
