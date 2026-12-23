"""Folders of labelled videos, decoded with TorchCodec."""

from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor
from torchvision.datasets import DatasetFolder

VIDEO_EXTENSIONS = (".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm")


class ClipReader:
    """Reader of short clips with evenly spaced frames."""

    def __init__(self, num_frames: int = 16, frame_stride: int = 4, *, random_start: bool) -> None:
        """Initialize the reader.

        Args:
            num_frames: Number of frames in a clip.
            frame_stride: Distance between two frames of the clip, in frames of the video.
            random_start: Whether to place the clip at random instead of in the middle.

        Raises:
            ImportError: If the video extra is not installed.
        """
        try:
            from torchcodec.decoders import VideoDecoder
        except ImportError as error:
            raise ImportError("videos need the video extra: uv add 'jepalib[video]'") from error

        self.decoder_type = VideoDecoder
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.random_start = random_start

    def __call__(self, path: str | Path) -> Tensor:
        """Read one clip.

        Args:
            path: Video file.

        Returns:
            Frames with shape (T, C, H, W) and values from 0 to 255.
        """
        decoder = self.decoder_type(path)
        return decoder.get_frames_at(self.frame_indices(len(decoder))).data

    def frame_indices(self, video_length: int) -> list[int]:
        """Choose the frames of a clip.

        Args:
            video_length: Number of frames in the video.

        Returns:
            Frame indices in order. Videos shorter than a clip repeat their last frame.
        """
        last_start = max(video_length - (self.num_frames - 1) * self.frame_stride - 1, 0)
        start = int(torch.randint(last_start + 1, (1,))) if self.random_start else last_start // 2
        indices = start + self.frame_stride * torch.arange(self.num_frames)
        return indices.clamp(max=video_length - 1).tolist()


def video_folder(
    folder: Path, reader: ClipReader, transform: Callable[[Tensor], Tensor]
) -> DatasetFolder:
    """Build a dataset of clips, one per video.

    Args:
        folder: Folder that holds one subfolder of videos per class.
        reader: Reader that takes a clip from a video.
        transform: Transform of frames with shape (T, C, H, W).

    Returns:
        The dataset of transformed clips and class indices.
    """
    return DatasetFolder(str(folder), reader, extensions=VIDEO_EXTENSIONS, transform=transform)
