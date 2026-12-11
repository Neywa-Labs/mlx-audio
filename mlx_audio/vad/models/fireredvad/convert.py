"""Convert an official FireRed Stream-VAD checkpoint to native MLX weights."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import mlx.core as mx
import numpy as np

from .config import ModelConfig
from .fireredvad import Model

if TYPE_CHECKING:
    import torch


def config_from_args(args: argparse.Namespace | dict[str, int]) -> ModelConfig:
    args = vars(args) if not isinstance(args, dict) else args
    if args["N2"] != 0:
        raise ValueError("Only the causal Stream-VAD checkpoint (N2=0) is supported")
    return ModelConfig(
        idim=args["idim"],
        odim=args["odim"],
        num_layers=args["R"],
        num_dnn_layers=args["M"],
        hidden_dim=args["H"],
        projection_dim=args["P"],
        lookback_order=args["N1"],
        lookback_stride=args["S1"],
    )


def convert_weights(weights: Mapping[str, torch.Tensor]) -> dict[str, mx.array]:
    converted = {}
    for key, value in weights.items():
        key = re.sub(r"\.fc([12])\.0\.", r".fc\1.", key)
        key = re.sub(r"\.dnns\.(\d+)\.", lambda m: f".dnns.{int(m[1]) // 3}.", key)
        value = value.detach().cpu().float().numpy()
        if key.endswith("lookback_filter.weight"):
            value = value.transpose(0, 2, 1)
        converted[key] = mx.array(value)
    return converted


def read_cmvn(path: str | Path) -> dict[str, list[float]]:
    try:
        import kaldiio
    except ImportError as e:
        raise ImportError(
            "Conversion requires torch and kaldiio: uv pip install 'torch>=2.6' kaldiio"
        ) from e
    stats = kaldiio.load_mat(str(path)).astype(np.float64)
    if stats.shape != (2, 81) or not np.all(np.isfinite(stats)) or stats[0, -1] < 1:
        raise ValueError(
            "Expected finite Kaldi CMVN stats with shape (2, 81) and a positive count"
        )
    mean = stats[0, :-1] / stats[0, -1]
    variance = stats[1, :-1] / stats[0, -1] - mean**2
    return {
        "mean": mean.tolist(),
        "inverse_std": (1 / np.sqrt(np.maximum(variance, 1e-20))).tolist(),
    }


def convert(model_dir: str | Path, output_dir: str | Path) -> Path:
    """Read official model.pth.tar and cmvn.ark; write config/CMVN/safetensors."""
    try:
        import torch
    except ImportError as e:
        raise ImportError(
            "Conversion requires torch and kaldiio: uv pip install 'torch>=2.6' kaldiio"
        ) from e
    source, output = Path(model_dir), Path(output_dir)
    if source.resolve() == output.resolve():
        raise ValueError("output_dir must differ from the source model directory")
    # Official checkpoints store argparse.Namespace; allow that type without
    # disabling PyTorch's restricted checkpoint unpickler.
    with torch.serialization.safe_globals([argparse.Namespace]):
        package = torch.load(
            source / "model.pth.tar", map_location="cpu", weights_only=True
        )
    config = config_from_args(package["args"])
    weights = convert_weights(package["model_state_dict"])
    cmvn = read_cmvn(source / "cmvn.ark")
    model = Model(config)
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    output.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(output / "model.safetensors"), weights)
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    (output / "cmvn.json").write_text(json.dumps(cmvn, indent=2) + "\n")
    for name in ("README.md", "LICENSE"):
        shutil.copyfile(Path(__file__).with_name(name), output / name)
    print(f"Converted FireRed Stream-VAD to {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", required=True, help="Official Stream-VAD directory"
    )
    parser.add_argument(
        "--output-dir", required=True, help="Directory for converted MLX model"
    )
    args = parser.parse_args()
    convert(args.model_dir, args.output_dir)


if __name__ == "__main__":
    main()
