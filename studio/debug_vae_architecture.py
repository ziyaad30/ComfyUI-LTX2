from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path


TEST_ID = "LTX2-VAE-ARCHITECTURE-MAP-007"


def inspect_video_vae_architecture(checkpoint_path: str) -> dict:
    """Build a metadata-only architecture map from the VAE checkpoint."""
    import torch
    from safetensors import safe_open

    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Video VAE checkpoint not found: {path}")
    if path.suffix.lower() != ".safetensors":
        raise ValueError("Expected a .safetensors checkpoint.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is disabled.")

    started = time.perf_counter()
    with safe_open(str(path), framework="pt", device="cuda:0") as checkpoint:
        metadata = checkpoint.metadata() or {}
        raw_config = metadata.get("config")
        if not raw_config:
            raise ValueError("Checkpoint metadata does not contain a VAE config.")
        config_root = json.loads(raw_config)
        config = config_root.get("vae", config_root)
        keys = sorted(checkpoint.keys())

        groups: Counter[str] = Counter()
        shapes: Counter[str] = Counter()
        parameter_count = 0
        for key in keys:
            tensor = checkpoint.get_slice(key)
            shape = tuple(int(x) for x in tensor.get_shape())
            parameter_count += math.prod(shape)
            parts = key.split(".")
            group = ".".join(parts[:3]) if len(parts) >= 3 else key
            groups[group] += 1
            shapes["x".join(map(str, shape))] += 1

    encoder_blocks = config.get("encoder_blocks", [])
    decoder_blocks = config.get("decoder_blocks", [])
    properties = torch.cuda.get_device_properties(0)
    elapsed = time.perf_counter() - started

    def stages(items):
        return [
            {"stage": name, **(options or {})}
            for name, options in items
        ]

    return {
        "test_id": TEST_ID,
        "result": "VAE_ARCHITECTURE_MAP_PASS",
        "checkpoint": path.name,
        "tensor_count": len(keys),
        "parameter_count": parameter_count,
        "latent_channels": config.get("latent_channels"),
        "encoder_base_channels": config.get("encoder_base_channels"),
        "decoder_base_channels": config.get("decoder_base_channels"),
        "patch_size": config.get("patch_size"),
        "encoder_stage_count": len(encoder_blocks),
        "decoder_stage_count": len(decoder_blocks),
        "encoder_stages": stages(encoder_blocks),
        "decoder_stages": stages(decoder_blocks),
        "tensor_groups": dict(groups.most_common(16)),
        "distinct_shape_count": len(shapes),
        "largest_shape_groups": dict(shapes.most_common(8)),
        "cuda_device": properties.name,
        "weights_loaded": False,
        "checkpoint_weight_tensor_reads": 0,
        "elapsed_seconds": round(elapsed, 3),
    }
