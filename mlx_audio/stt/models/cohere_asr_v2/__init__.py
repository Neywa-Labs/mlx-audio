import json
import shutil
from pathlib import Path

import mlx.core as mx

from .cohere_asr_v2 import Model, ModelConfig, _is_alignment_weight_key

__all__ = [
    "Model",
    "ModelConfig",
    "copy_supporting_files",
    "load_alignment_weights",
    "load_runtime_weights",
    "load_source_weights",
]


def _model_weight_files(model_path):
    # fp8_scales.safetensors is calibration metadata, not model parameters.
    files = sorted(Path(model_path).glob("model*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No model safetensors found in {model_path}")
    return files


def load_source_weights(model_path):
    weights = {}
    for path in _model_weight_files(model_path):
        weights.update(mx.load(str(path)))
    return weights


def load_runtime_weights(model_path):
    # Defer float32 alignment heads until word_timestamps=True is requested.
    weights = {}
    for path in _model_weight_files(model_path):
        for key, value in mx.load(str(path)).items():
            if not _is_alignment_weight_key(key):
                weights[key] = value
    return weights


def load_alignment_weights(model_path):
    model_path = Path(model_path)
    index_path = model_path / "model.safetensors.index.json"
    files = None
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text()).get("weight_map", {})
        shards = sorted(
            {
                model_path / shard
                for key, shard in weight_map.items()
                if _is_alignment_weight_key(key)
            }
        )
        if shards:
            files = shards
    if files is None:
        files = _model_weight_files(model_path)
    weights = {}
    for path in files:
        for key, value in mx.load(str(path)).items():
            if _is_alignment_weight_key(key):
                weights[key] = value
    return weights


def copy_supporting_files(source, dest):
    source = Path(source)
    dest = Path(dest)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "processor_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "README.md",
        "LICENSE",
    ):
        path = Path(source) / name
        if path.is_file():
            shutil.copy2(path, dest / name)
    alignment_tokenizer = source / "alignment_tokenizer"
    if alignment_tokenizer.is_dir():
        shutil.copytree(
            alignment_tokenizer, dest / "alignment_tokenizer", dirs_exist_ok=True
        )
