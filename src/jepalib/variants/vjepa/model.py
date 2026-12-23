"""V-JEPA model.

Reference: https://arxiv.org/abs/2404.08471
"""

from typing import Self, override

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from jepalib.base import JEPAModel
from jepalib.evaluation import collapse_metrics
from jepalib.nn import Predictor, VideoTransformer, gather_tokens, normalize_targets, sincos_3d
from jepalib.variants.vjepa.config import VJEPAConfig
from jepalib.variants.vjepa.masking import TubeMasks, VJEPABatch


class VJEPA(JEPAModel):
    """Joint embedding predictive architecture for video.

    Attributes:
        config: Configuration of the model.
        context_encoder: Encoder trained by gradient descent.
        target_encoder: Moving average of context_encoder that receives no gradients.
        predictor: Narrow Transformer trained by gradient descent.
    """

    def __init__(self, config: VJEPAConfig | None = None) -> None:
        """Initialize the context encoder, target encoder, and predictor.

        Args:
            config: Configuration of the model, or None for ViT-B/16 at 16x224x224.
        """
        super().__init__()
        self.config = config if config is not None else VJEPAConfig()
        self.context_encoder = VideoTransformer(
            self.config.encoder,
            num_steps=self.config.num_steps,
            grid_size=self.config.grid_size,
            tubelet_size=self.config.tubelet_size,
            patch_size=self.config.patch_size,
            in_channels=self.config.in_channels,
        )
        self.target_encoder = self.config.target.build(self.context_encoder)
        self.predictor = Predictor(
            self.config.predictor,
            encoder_dim=self.config.encoder.embed_dim,
            positions=sincos_3d(
                self.config.predictor.embed_dim, self.config.num_steps, self.config.grid_size
            ),
            num_mask_tokens=2,
            zero_init_mask_tokens=True,
        )
        self._metrics: dict[str, Tensor] = {}

    @override
    def train(self, mode: bool = True) -> Self:
        """Set the training mode, keeping the target encoder in evaluation mode.

        Args:
            mode: Whether to enable training mode for the other submodules.

        Returns:
            The model itself.
        """
        super().train(mode)
        self.target_encoder.eval()
        return self

    @override
    def forward(self, batch: VJEPABatch) -> Tensor:
        """Compute the L1 distance between predicted and target representations.

        The targets are normalized once more, without learned weights.

        Args:
            batch: Clips with their short-range and long-range masks.

        Returns:
            The scalar loss, averaged over both masks.
        """
        representations = self.encode_targets(batch.clips)
        targets = normalize_targets(representations)
        short_range_loss = self._masked_loss(batch.clips, targets, batch.short_range, 0)
        long_range_loss = self._masked_loss(batch.clips, targets, batch.long_range, 1)

        self._metrics = {
            "short_range_hidden": batch.short_range.hidden_share.mean(),
            "long_range_hidden": batch.long_range.hidden_share.mean(),
            **collapse_metrics(representations),
        }
        return 0.5 * (short_range_loss + long_range_loss)

    @torch.no_grad()
    def encode_targets(self, clips: Tensor) -> Tensor:
        """Encode complete clips into the representations to predict, before normalization.

        Args:
            clips: Clips with shape (B, C, T, H, W).

        Returns:
            Target representations of every token with shape (B, N, D).
        """
        return self.target_encoder(clips)

    @override
    def encode(self, images: Tensor, num_layers: int = 1) -> Tensor:
        """Encode complete clips or images with the target encoder.

        Args:
            images: Clips with shape (B, C, T, H, W), or images with shape (B, C, H, W), which are
                encoded as still clips of one time step.
            num_layers: Number of Transformer blocks at the end whose outputs are concatenated.

        Returns:
            Token representations with shape (B, N, num_layers * D).
        """
        if images.ndim == 4:
            images = images.unsqueeze(2).expand(-1, -1, self.config.tubelet_size, -1, -1)
        return self.target_encoder(images, num_layers=num_layers)

    @torch.no_grad()
    def surprise(self, clips: Tensor, num_context_steps: int, mask_index: int = 1) -> Tensor:
        """Predict the end of clips from their beginning and measure the error.

        The context encoder only sees the first time steps, and the predictor fills in the rest.
        Training hides the same patches in every time step instead, so predicting the future is
        something the model was never trained for.

        Args:
            clips: Clips with shape (B, C, T, H, W), as long as the ones used for training.
            num_context_steps: Number of time steps to show.
            mask_index: Index of the mask token that stands for the future, by default the one of
                the long-range masks.

        Returns:
            Mean absolute error of every future time step with shape (B, steps - context steps).

        Raises:
            ValueError: If the context is empty or leaves nothing to predict, or if the clips do
                not have the size used for training.
        """
        num_steps, grid_size = self.config.num_steps, self.config.grid_size
        size = (self.config.num_frames, self.config.image_size, self.config.image_size)
        if clips.shape[2:] != size:
            raise ValueError(f"expected clips of size {size}, got {tuple(clips.shape[2:])}")
        if not 0 < num_context_steps < num_steps:
            raise ValueError(
                f"num_context_steps must be between 0 and {num_steps}, got {num_context_steps}"
            )

        ids = torch.arange(num_steps * grid_size**2, device=clips.device).expand(len(clips), -1)
        context_ids, future_ids = ids.tensor_split([num_context_steps * grid_size**2], dim=1)
        context_tokens = self.context_encoder(clips, context_ids)
        predictions = self.predictor(context_tokens, context_ids, future_ids, mask_index)
        targets = gather_tokens(normalize_targets(self.encode_targets(clips)), future_ids)
        errors = (predictions.float() - targets).abs().mean(-1)
        return errors.unflatten(1, (-1, grid_size**2)).mean(-1)

    @property
    @override
    def max_feature_layers(self) -> int:
        """Largest num_layers that encode accepts, the depth of the encoder."""
        return self.config.encoder.depth

    @override
    def trainable_parameters(self) -> list[nn.Parameter]:
        """List the parameters of the context encoder and the predictor.

        Returns:
            The parameters in a stable order, which optimizer checkpoints rely on.
        """
        return [*self.context_encoder.parameters(), *self.predictor.parameters()]

    @override
    def on_step_end(self, step: int, total_steps: int) -> dict[str, float]:
        """Move the target encoder toward the context encoder.

        Args:
            step: Index of the optimizer step that just ran.
            total_steps: Number of optimizer steps that the schedules are stretched over.

        Returns:
            The momentum that was used, the hidden fraction of both masks, and the collapse
            metrics of the target representations.
        """
        momentum = self.config.target.momentum(step, total_steps)
        self.config.target.update(self.target_encoder, self.context_encoder, momentum)
        metrics = {name: value.item() for name, value in self._metrics.items()}
        return {"ema_momentum": momentum, **metrics}

    def _masked_loss(
        self, clips: Tensor, targets: Tensor, masks: TubeMasks, mask_index: int
    ) -> Tensor:
        """Predict the hidden tokens of one mask from its visible ones.

        Args:
            clips: Clips with shape (B, C, T, H, W).
            targets: Normalized target representations of every token with shape (B, N, D).
            masks: Visible and hidden tokens.
            mask_index: Index of the mask token that belongs to this kind of mask.

        Returns:
            The mean absolute error over hidden tokens and dimensions.
        """
        context_tokens = self.context_encoder(clips, masks.visible_ids)
        predictions = self.predictor(
            context_tokens, masks.visible_ids, masks.hidden_ids, mask_index
        )
        return F.l1_loss(predictions.float(), gather_tokens(targets, masks.hidden_ids))
