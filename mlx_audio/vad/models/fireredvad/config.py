from dataclasses import dataclass

from mlx_audio.base import BaseModelArgs


@dataclass
class ModelConfig(BaseModelArgs):
    """FireRed Stream-VAD network and postprocessing configuration."""

    model_type: str = "fireredvad"
    sample_rate: int = 16000
    idim: int = 80
    odim: int = 1
    num_layers: int = 8
    num_dnn_layers: int = 1
    hidden_dim: int = 256
    projection_dim: int = 128
    lookback_order: int = 20
    lookback_stride: int = 1
    smooth_window_size: int = 5
    speech_threshold: float = 0.5
    pad_start_frame: int = 5
    min_speech_frame: int = 8
    max_speech_frame: int = 2000
    min_silence_frame: int = 20
    chunk_max_frame: int = 30000

    def __post_init__(self):
        if self.sample_rate != 16000 or self.idim != 80 or self.odim != 1:
            raise ValueError(
                "FireRed Stream-VAD requires 16 kHz, 80 mel bins and one output"
            )
        for name in (
            "num_layers",
            "num_dnn_layers",
            "hidden_dim",
            "projection_dim",
            "lookback_order",
            "lookback_stride",
            "smooth_window_size",
            "min_speech_frame",
            "max_speech_frame",
            "min_silence_frame",
            "chunk_max_frame",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if not 0 <= self.speech_threshold <= 1:
            raise ValueError("speech_threshold must be in [0, 1]")
        if self.pad_start_frame < 0:
            raise ValueError("pad_start_frame must be nonnegative")
        if self.max_speech_frame < self.min_speech_frame:
            raise ValueError("max_speech_frame must be >= min_speech_frame")
